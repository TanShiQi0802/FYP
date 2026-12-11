from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from vanguard_fl.protocol.beacon import randk_seed
from vanguard_fl.protocol.quantize import AdaptiveClipper
from vanguard_fl.protocol.sparsify import densify, plan
from .baselines import Setup, resolve
from .dp import (ORDERS, calibrate_noise, distributed_epsilon, epsilon_from_rdp,
                 honest_noise_cohort, local_epsilon, signed_indicator_sum)
from .harness import make_harness

@dataclass
class EngineLog:
    round_no: int
    ok: bool
    reason: str = ""
    n_included: int = 0
    clip: float = float("nan")
    fraction_within_clip: float = float("nan")
    seconds_crypto: float = 0.0
    bytes_up: float = 0.0
    bytes_down: float = 0.0
    epsilon: float = 0.0
    accuracy: float = float("nan")
    loss: float = float("nan")
    seconds_local_training: float = 0.0
    stats: Dict[str, float] = field(default_factory=dict)

def sent_dim(dim: int, sparsity: float) -> int:
    return max(1, int(round(dim * float(sparsity))))

def default_indicator_std(setup: Setup) -> float:
    cohort = honest_noise_cohort(setup.min_cohort, setup.n_clients, setup.corruption_fraction)
    return max(1.0, cohort / 20.0)

def calibrate_for_epsilon(setup: Setup, target_epsilon: float, *, rounds: int, delta: float, dim: int, sparsity: float, clip: float, indicator_std: float = 0.0, modulus: int = 1 << 32) -> float:
    privacy = setup.baseline.privacy
    k = sent_dim(dim, sparsity)
    if privacy == "distributed":
        n = setup.n_clients
        cohort = honest_noise_cohort(setup.min_cohort, n, setup.corruption_fraction)
        return calibrate_noise(lambda z: distributed_epsilon(z, clip=clip, n_clients=n, noise_cohort=cohort, dim=k, rounds=rounds, delta=delta, indicator_std=indicator_std, modulus=modulus), target_epsilon)
    if privacy == "local":
        return calibrate_noise(lambda z: local_epsilon(z, rounds=rounds, delta=delta), target_epsilon)

    raise ValueError(f"{setup.label} adds no DP noise")

class ComparisonEngine:
    def __init__(self, label: str, client_ids: Sequence[int], dim: int, *,
                 sparsity: float = 1.0, clip: float = 1.0, clip_strategy: str = "fixed",
                 clip_target_quantile: float = 0.5, clip_lr: float = 0.2,
                 clip_decay: float = 0.99, dropout: float = 0.0, late_dropout: float = 0.0,
                 corruption_fraction: float = 0.2, failure_prob: float = 1e-6,
                 noise_multiplier: float = 0.0, indicator_std: Optional[float] = None,
                 delta: float = 1e-5, error_feedback: bool = True, seed: int = 0,
                 beacon_provider: Optional[Callable[[int], bytes]] = None,
                 setup: Optional[Setup] = None, modulus: int = 1 << 32) -> None:
        self.client_ids = list(client_ids)
        n = len(self.client_ids)
        self.dim = dim
        self.sparsity = sparsity
        self.dropout, self.late_dropout = dropout, late_dropout
        self.error_feedback = error_feedback
        self.delta = delta
        self.setup = setup or resolve(label, n, dropout + late_dropout, corruption_fraction, failure_prob)
        send_indicator = clip_strategy == "quantile"
        privacy = self.setup.baseline.privacy
        if privacy == "local" and send_indicator:
            raise ValueError("B5 supports only the 'fixed' and 'decay' clip strategies; the quantle strategy would send each client's clip bit in the clear")
        if privacy == "distributed" and send_indicator and indicator_std is None:
            indicator_std = default_indicator_std(self.setup)

        if beacon_provider is None:
            import hashlib
            import secrets
            salt = secrets.token_bytes(32)
            beacon_provider = lambda r: hashlib.sha256(salt + int(r).to_bytes(8, "big")).digest()

        self.h = make_harness(self.setup, self.client_ids, beacon_provider, sparsity=sparsity,
                              clip=clip, noise_multiplier=noise_multiplier,
                              send_indicator=send_indicator,
                              indicator_std=indicator_std or 0.0,
                              failure_prob=failure_prob, modulus=modulus
                            )

        self.clipper = AdaptiveClipper(clip, clip_strategy, clip_target_quantile, clip_lr, clip_decay)
        self.residual: Dict[int, np.ndarray] = {c: np.zeros(dim) for c in self.client_ids}
        self.rng = np.random.default_rng(seed)
        self.rdp = np.zeros(len(ORDERS))
        self.logs: List[EngineLog] = []

    def draw_dropouts(self) -> Tuple[Set[int], Set[int]]:
        n = len(self.client_ids)
        early = int(round(n * self.dropout))
        late = int(round(n * self.late_dropout))
        perm = self.rng.permutation(self.client_ids)
        return set(perm[:early].tolist()), set(perm[early:early + late].tolist())

    def with_residual(self, cid: int, delta: np.ndarray) -> np.ndarray:
        delta = np.asarray(delta, dtype=np.float64)
        return delta + self.residual[cid] if self.errot_feedback else delta

    @property
    def epsilon(self) -> float:
        if not self.rdp.any():
            return 0.0
        return epsilon_from_rdp(self.rdp, self.delta)[0]

    def run_round(self, round_no: int, global_flat: np.ndarray, deltas: Dict[int, np.ndarray],
                  drop_before_payload: Set[int], drop_before_release: Set[int]) -> Tuple[EngineLog, Optional[np.ndarray]]:
        n = len(self.client_ids)
        clip = self.clipper.clip
        self.h.quantizer.refresh(clip=clip, n_clients=n)
        t0 = time.perf_counter()
        result = self.h.driver.run( round_no=round_no, weights=np.asarray(global_flat, dtype=np.float32),
            gradient_fn=lambda cid: deltas[cid], quantizer=self.h.quantizer, clip=clip,
            drop_before_payload=drop_before_payload, drop_before_release=drop_before_release)
        seconds = time.perf_counter() - t0
        log = EngineLog(round_no=round_no, ok=result.ok, reason=result.reason,
                        n_included=result.n_included, clip=clip, seconds_crypto=seconds,
                        bytes_up=result.stats.get("bytes_up", 0.0),
                        bytes_down=result.stats.get("bytes_down", 0.0),
                        epsilon=self.epsilon, stats=dict(result.stats))

        if not result.ok:
            self.logs.append(log)
            return log, None

        indices, k = plan(self.dim, self.sparsity, randk_seed(self.h.beacon(), round_no), round_no)
        mean_sparse = result.aggregate / max(result.n_included, self.dim)
        new_global = (np.asarray(global_flat, dtype=np.float64) + densify(mean_sparse, indices, self.dim))

        if self.error_feedback:
            sent = np.zeros(self.dim, dtype=bool)
            sent[indices] = True

            for cid, d in deltas.items():
                r = np.array(d, dtype=np.float64, copy=True)
                r[sent] = 0.0
                self.residual[cid] = r
        frac = result.fraction_within_clip
        if self.setup.baseline.privacy == "distributed" and frac is not None:
            noisy = signed_indicator_sum(frac, result.n_included, self.h.quantizer.modulus)
            frac = noisy / result.n_included
        if frac is not None:
            log.fraction_within_clip = frac
        if self.clipper.strategy == "quantile":
            self.clipper.update(frac)
        else:
            self.clipper.update()

        rdp = self.h.round_rdp(k)
        if rdp is not None:
            self.rdp = self.rdp + rdp
        log.epsilon = self.epsilon
        self.logs.append(log)
        return log, new_global
        

        