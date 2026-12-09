from __future__ import annotations
from typing import Callable, Optional, Sequence, Set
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

        adverts = [c.advertise(round_no) for c in self.clients.values()]
        reveals = None

        if getattr(self.server.beacon_source, "needs_reveals", False):
            reveals = {c.id: c.reveal_beacon_contribution() for c in self.clients.values()}
        setup = self.server.open_round(adverts, round_no, reveals=reveals)

        if tamper:
            setup = tamper("setup", setup) or setup

        outbox = []
        for c in self.clients.values():
            outbox.extend(c.on_setup(setup))
        routed = self.server.route_shares(outbox)
        for cid, msgs in routed.items():
            self.clients[cid].on_shares(msgs, setup)

        broadcast = self.server.broadcast_model(weights, clip)
        payloads = []
        for cid, c in self.clients.items():
            if cid in drop_p:
                continue
            payloads.append(c.compute_payload(broadcast, gradient_fn(cid), quantizer, self.sparsity))

        if tamper:
            payloads = tamper("payloads", payloads) or payloads

        self.server.collect(payloads)
        ann = self.server.announce_roster()
        if tamper:
            ann = tamper("roster", ann) or ann

        releases = [c.on_roster(ann) for cid, c in self.clients.items() if cid not in drop_r]

        return self.server.aggregate(releases, quantizer)
        