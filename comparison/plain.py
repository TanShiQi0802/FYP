from __future__ import annotations
import time
from typing import Callable, Optional, Sequence, Set
import numpy as np
from vanguard_fl.privacy import noise_rng
from vanguard_fl.protocol.beacon import ExternalBeacon, randk_seed
from vanguard_fl.protocol.messages import ModelBroadcast, RoundResult
from vanguard_fl.protocol.quantize import clip_l2
from vanguard_fl.protocol.server import model_hash
from vanguard_fl.protocol.sparsify import plan

HEADER_BYTES = 8


class PlainRound:
    def __init__(self, client_ids: Sequence[int], sparsity: float, beacon_provider: Callable[[int], bytes], *,
                 local_noise_multiplier: float = 0.0, send_indicator: bool = False,
                 noise_seed: Optional[int] = None) -> None:
        if local_noise_multiplier > 0 and send_indicator:
            raise ValueError("local DP with the quantile clip strategy would send each client's clip bit "
                             "in the clear; use 'fixed' or 'decay'")
        self.client_ids = list(client_ids)
        self.sparsity = sparsity
        self.source = ExternalBeacon(beacon_provider)
        self.local_noise_multiplier = local_noise_multiplier
        self.send_indicator = send_indicator
        self._noise = noise_rng(noise_seed)
        self.beacon: bytes = b""

    def run(self, round_no: int, weights: np.ndarray, gradient_fn: Callable[[int], np.ndarray],
            quantizer=None, clip: float = 1.0, drop_before_payload: Optional[Set[int]] = None,
            drop_before_release: Optional[Set[int]] = None, tamper=None) -> RoundResult:
        t0 = time.perf_counter()
        dropped = set(drop_before_payload or ())
        self.beacon = self.source.for_round(round_no)
        seed = randk_seed(self.beacon, round_no)
        broadcast = ModelBroadcast(round_no=round_no, weights=weights, model_hash=model_hash(weights, round_no),
                                   sparsity_seed=seed, clip=clip)
        bytes_down = broadcast.nbytes() * len(self.client_ids)

        total = None
        within_count = 0
        n = 0
        bytes_up = 0
        indices = None
        client_times = []
        server_time = 0.0
        for cid in self.client_ids:
            if cid in dropped:
                continue
            g = np.asarray(gradient_fn(cid), dtype=np.float64)
            c0 = time.perf_counter()
            if indices is None:
                indices, _ = plan(g.size, self.sparsity, seed, round_no)
            clipped_full, _, within = clip_l2(g, clip)
            x = clipped_full[indices]
            if self.local_noise_multiplier > 0:
                x = x + self._noise.normal(0.0, self.local_noise_multiplier * clip, x.size)
            x = x.astype(np.float32)
            client_times.append(time.perf_counter() - c0)
            s0 = time.perf_counter()
            total = x.astype(np.float64) if total is None else total + x
            server_time += time.perf_counter() - s0
            within_count += int(within)
            n += 1
            bytes_up += HEADER_BYTES + x.size * 4 + (4 if self.send_indicator else 0)

        elapsed = time.perf_counter() - t0
        stats = {"bytes_up": float(bytes_up), "bytes_down": float(bytes_down),
                 "n_dropped": float(len(self.client_ids) - n), "phase4_reconstruct": 0.0,
                 "plain_aggregate": elapsed,
                 "client_seconds_mean": float(np.mean(client_times)) if client_times else 0.0,
                 "client_seconds_max": float(np.max(client_times)) if client_times else 0.0,
                 "client_seconds_total": float(np.sum(client_times)) if client_times else 0.0,
                 "server_seconds": float(server_time)}
        if n == 0:
            return RoundResult(round_no, False, reason="no payloads received", stats=stats)
        return RoundResult(round_no=round_no, ok=True, aggregate=total, n_included=n,
                           fraction_within_clip=(within_count / n) if self.send_indicator else None,
                           indicator_sum=float(within_count) if self.send_indicator else None, stats=stats)
