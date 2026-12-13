from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional
import numpy as np
from ..privacy import noisy_scale, rounding_norm_bound, skellam_round_rdp

MOD = 1 << 32
HALF = 1 << 31
MAX_ROUNDING_TRIES = 200

@dataclass
class Quantizer:
    clip: float
    n_clients: int
    modulus: int = MOD
    noise_multiplier: float = 0.0
    noise_cohort: int = 1
    indicator_std: float = 0.0
    send_indicator: bool = True
    randomized: bool = True
    tail: float = 8.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.refresh()

    @property
    def private(self) -> bool:
        return self.noise_multiplier > 0

    def refresh(self, clip: float | None = None, n_clients: int | None = None) -> None:
        if clip is not None:
            self.clip = clip
        if n_clients is not None:
            self.n_clients = n_clients
        self.scale = noisy_scale(self.modulus, self.n_clients, self.clip,
                                 self.noise_multiplier, self.noise_cohort, self.tail)

    def _round(self, scaled: np.ndarray) -> np.ndarray:
        if not self.randomized:
            return np.rint(scaled)
        low = np.floor(scaled)
        return low + (self._rng.random(scaled.shape) < (scaled - low))

    def norm_bound(self, dim: int) -> float:
        return rounding_norm_bound(self.scale, self.clip, dim)

    def encode(self, vec: np.ndarray, conditional: Optional[bool] = None) -> np.ndarray:
        scaled = np.asarray(vec, dtype=np.float64) * self.scale
        limit = (self.modulus // 2) - 1
        if np.any(np.abs(scaled) > limit - 1):
            raise ValueError("Quantized value exceeds the modulus. The gradient was not clipped")
        q = self._round(scaled)
        if (self.private if conditional is None else conditional) and self.randomized:
            bound_sq = self.norm_bound(scaled.size) ** 2
            tries = 1
            while float(q @ q) > bound_sq:
                if tries >= MAX_ROUNDING_TRIES:
                    raise ValueError("conditional rounding could not meet the norm bound; the input exceeds the clip")
                q = self._round(scaled)
                tries += 1
        return np.mod(q.astype(np.int64), self.modulus).astype(np.uint32)

    def decode(self, agg: np.ndarray) -> np.ndarray:
        signed = agg.astype(np.int64)
        signed = np.where(signed >= self.modulus // 2, signed - self.modulus, signed)
        return signed.astype(np.float64) / self.scale

    def client_noise_variance(self) -> float:
        sigma_int = self.noise_multiplier * self.scale * self.clip
        return sigma_int ** 2 / max(self.noise_cohort, 1)

    def indicator_client_variance(self) -> float:
        return self.indicator_std ** 2 / max(self.noise_cohort, 1)

    def aggregate_noise_std(self, n_included: int) -> float:
        return self.noise_multiplier * self.clip * math.sqrt(max(n_included, 0) / max(self.noise_cohort, 1))

    def round_rdp(self, dim: int) -> Optional[np.ndarray]:
        if not self.private:
            return None
        ind = self.indicator_std if self.send_indicator else 0.0
        return skellam_round_rdp(self.scale, self.clip, dim, self.noise_multiplier, ind)

def clip_l2(vec: np.ndarray, clip: float) -> tuple[np.ndarray, float, bool]:
    norm = float(np.linalg.norm(vec))
    if norm <= clip or norm == 0.0:
        return vec, norm, True
    return vec*(clip/norm), norm, False

class AdaptiveClipper:
    def __init__(self, initial: float, strategy: str = "quantile", target_quantile: float = 0.5, lr: float = 0.2, decay: float = 0.99, minimum: float = 1e-3) -> None:
        if strategy not in ("decay", "quantile", "fixed"):
            raise ValueError(f"Unknown clipping strategy {strategy!r}")
        self.clip = float(initial)
        self.strategy = strategy
        self.target = target_quantile
        self.lr = lr
        self.decay = decay
        self.minimum = minimum
        self.history = [self.clip]

    def update(self, fraction_within: float | None = None) -> float:
        if self.strategy == "fixed":
            pass
        elif self.strategy == "decay":
            self.clip = max(self.minimum, self.clip * self.decay)
        else:
            if fraction_within is None:
                raise ValueError("Quantile strategy needs the aggregated indicator")
            frac = min(max(fraction_within, 0.0), 1.0)
            self.clip = max(self.minimum, self.clip * math.exp(-self.lr*(frac - self.target)))

        self.history.append(self.clip)
        return self.clip
