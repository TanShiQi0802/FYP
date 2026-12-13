from __future__ import annotations
import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from vanguard_fl.privacy import PrivacyAccountant, default_indicator_std
from vanguard_fl.protocol.beacon import randk_seed
from vanguard_fl.protocol.quantize import AdaptiveClipper
from vanguard_fl.protocol.sparsify import densify, plan
from .baselines import Setup, resolve
from .dp import noise_cohort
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


def indicator_std_for(setup: Setup, clip_strategy: str, indicator_std: Optional[float] = None) -> float:
    if setup.baseline.privacy != "distributed" or clip_strategy != "quantile":
        return 0.0
    return default_indicator_std(noise_cohort(setup)) if indicator_std is None else indicator_std


def public_beacon_provider() -> Callable[[int], bytes]:
    salt = secrets.token_bytes(32)
    return lambda r: hashlib.sha256(salt + int(r).to_bytes(8, "big")).digest()


class ComparisonEngine:
    def __init__(self, label: str, client_ids: Sequence[int], dim: int, *, sparsity: float = 1.0,
                 clip: float = 1.0, clip_strategy: str = "fixed", clip_target_quantile: float = 0.5,
                 clip_lr: float = 0.2, clip_decay: float = 0.99, dropout: float = 0.0,
                 late_dropout: float = 0.0, corruption_fraction: float = 0.2, failure_prob: float = 1e-6,
                 noise_multiplier: float = 0.0, indicator_std: Optional[float] = None, delta: float = 1e-5,
                 error_feedback: bool = True, seed: int = 0,
                 beacon_provider: Optional[Callable[[int], bytes]] = None, setup: Optional[Setup] = None,
                 modulus: int = 1 << 32) -> None:
        self.client_ids = list(client_ids)
        n = len(self.client_ids)
        self.dim = dim
        self.sparsity = sparsity
        self.dropout, self.late_dropout = dropout, late_dropout
        self.error_feedback = error_feedback
        self.setup = setup or resolve(label, n, dropout + late_dropout, corruption_fraction, failure_prob)

        send_indicator = clip_strategy == "quantile"
        if self.setup.baseline.privacy == "local" and send_indicator:
            raise ValueError("B5 supports only the 'fixed' and 'decay' clip strategies: the quantile strategy "
                             "would send each client's clip bit in the clear")
        self.indicator_std = indicator_std_for(self.setup, clip_strategy, indicator_std)

        self.h = make_harness(self.setup, self.client_ids, beacon_provider or public_beacon_provider(),
                              sparsity=sparsity, clip=clip, noise_multiplier=noise_multiplier,
                              send_indicator=send_indicator, indicator_std=self.indicator_std,
                              failure_prob=failure_prob, modulus=modulus)
        self.clipper = AdaptiveClipper(clip, clip_strategy, clip_target_quantile, clip_lr, clip_decay)
        self.residual: Dict[int, np.ndarray] = {c: np.zeros(dim) for c in self.client_ids}
        self.rng = np.random.default_rng(seed)
        self.accountant = PrivacyAccountant(delta)
        self.logs: List[EngineLog] = []

    def draw_dropouts(self) -> Tuple[Set[int], Set[int]]:
        n = len(self.client_ids)
        early = int(round(n * self.dropout))
        late = int(round(n * self.late_dropout))
        perm = self.rng.permutation(self.client_ids)
        return set(perm[:early].tolist()), set(perm[early:early + late].tolist())

    def with_residual(self, cid: int, delta: np.ndarray) -> np.ndarray:
        delta = np.asarray(delta, dtype=np.float64)
        return delta + self.residual[cid] if self.error_feedback else delta

    @property
    def epsilon(self) -> float:
        return self.accountant.epsilon

    def run_round(self, round_no: int, global_flat: np.ndarray, deltas: Dict[int, np.ndarray],
                  drop_before_payload: Set[int], drop_before_release: Set[int]
                  ) -> Tuple[EngineLog, Optional[np.ndarray]]:
        n = len(self.client_ids)
        clip = self.clipper.clip
        self.h.quantizer.refresh(clip=clip, n_clients=n)
        t0 = time.perf_counter()
        result = self.h.driver.run(round_no=round_no, weights=np.asarray(global_flat, dtype=np.float32),
                                   gradient_fn=lambda cid: deltas[cid], quantizer=self.h.quantizer, clip=clip,
                                   drop_before_payload=drop_before_payload,
                                   drop_before_release=drop_before_release)
        seconds = time.perf_counter() - t0
        log = EngineLog(round_no=round_no, ok=result.ok, reason=result.reason, n_included=result.n_included,
                        clip=clip, seconds_crypto=seconds, bytes_up=result.stats.get("bytes_up", 0.0),
                        bytes_down=result.stats.get("bytes_down", 0.0), epsilon=self.epsilon,
                        stats=dict(result.stats))
        if not result.ok:
            self.logs.append(log)
            return log, None

        indices, k = plan(self.dim, self.sparsity, randk_seed(self.h.beacon(), round_no), round_no)
        mean_sparse = result.aggregate / max(result.n_included, 1)
        new_global = np.asarray(global_flat, dtype=np.float64) + densify(mean_sparse, indices, self.dim)

        if self.error_feedback:
            sent = np.zeros(self.dim, dtype=bool)
            sent[indices] = True
            for cid, d in deltas.items():
                r = np.array(d, dtype=np.float64, copy=True)
                r[sent] = 0.0
                self.residual[cid] = r

        frac = result.fraction_within_clip
        if frac is not None:
            log.fraction_within_clip = frac
        if self.clipper.strategy == "quantile":
            self.clipper.update(frac)
        else:
            self.clipper.update()

        log.epsilon = self.accountant.spend(self.h.round_rdp(k))
        self.logs.append(log)
        return log, new_global
