from __future__ import annotations
import time
from typing import Callable, Dict, Optional, Sequence, Set
import numpy as np
from .client import Client
from .messages import RoundResult
from .quantize import Quantizer
from .server import Server


class SecureAggregationRound:
    def __init__(self, server: Server, clients: Sequence[Client], sparsity: float = 1.0) -> None:
        self.server = server
        self.clients = {c.id: c for c in clients}
        self.sparsity = sparsity

    def run(self, round_no: int, weights: np.ndarray, gradient_fn: Callable[[int], np.ndarray], quantizer: Quantizer, clip: float, drop_before_payload: Optional[Set[int]] = None, drop_before_release: Optional[Set[int]] = None, tamper: Optional[Callable[[str, object], object]] = None) -> RoundResult:
        drop_p = set(drop_before_payload or ())
        drop_r = set(drop_before_release or ()) | drop_p
        client_time: Dict[int, float] = {cid: 0.0 for cid in self.clients}
        server_time = 0.0

        def on_client(cid, fn, *args):
            t0 = time.perf_counter()
            out = fn(*args)
            client_time[cid] += time.perf_counter() - t0
            return out

        def on_server(fn, *args, **kwargs):
            nonlocal server_time
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            server_time += time.perf_counter() - t0
            return out

        adverts = [on_client(cid, c.advertise, round_no) for cid, c in self.clients.items()]
        reveals = None
        if getattr(self.server.beacon_source, "needs_reveals", False):
            reveals = {cid: on_client(cid, c.reveal_beacon_contribution) for cid, c in self.clients.items()}
        setup = on_server(self.server.open_round, adverts, round_no, reveals=reveals)

        if tamper:
            setup = tamper("setup", setup) or setup

        views = on_server(self.server.deliver_setup, setup)
        outbox = []
        for cid, c in self.clients.items():
            outbox.extend(on_client(cid, c.on_setup, views[cid]))
        routed = on_server(self.server.route_shares, outbox)
        for cid, msgs in routed.items():
            on_client(cid, self.clients[cid].on_shares, msgs, views[cid])

        broadcast = on_server(self.server.broadcast_model, weights, clip)
        payloads = []
        for cid, c in self.clients.items():
            if cid in drop_p:
                continue
            grad = gradient_fn(cid)
            payloads.append(on_client(cid, c.compute_payload, broadcast, grad, quantizer, self.sparsity))

        if tamper:
            payloads = tamper("payloads", payloads) or payloads

        on_server(self.server.collect, payloads)
        ann = on_server(self.server.announce_roster)
        if tamper:
            ann = tamper("roster", ann) or ann

        releases = [on_client(cid, c.on_roster, ann) for cid, c in self.clients.items() if cid not in drop_r]

        result = on_server(self.server.aggregate, releases, quantizer)
        times = np.array(list(client_time.values()))
        result.stats.update({
            "client_seconds_mean": float(times.mean()),
            "client_seconds_max": float(times.max()),
            "client_seconds_total": float(times.sum()),
            "server_seconds": float(server_time),
        })
        return result
