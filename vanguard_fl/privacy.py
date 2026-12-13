from __future__ import annotations
import math
import secrets
from typing import Callable, Optional, Sequence, Tuple
import numpy as np

ORDERS: Tuple[int, ...] = tuple(range(2, 257)) + (320, 384, 512, 768, 1024)
DEFAULT_DELTA = 1e-5
ROUNDING_BETA = math.exp(-0.5)
_MAX_POISSON_LAM = 1e18


def noise_rng(seed: Optional[int] = None) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(secrets.randbits(128) if seed is None else seed))


def sample_skellam(rng: np.random.Generator, variance: float, size: int) -> np.ndarray:
    if variance <= 0:
        return np.zeros(size, dtype=np.int64)
    lam = variance / 2.0
    if lam > _MAX_POISSON_LAM:
        raise ValueError(f"Skellam variance {variance:.3g} is too large to sample")
    return rng.poisson(lam, size).astype(np.int64) - rng.poisson(lam, size).astype(np.int64)


def rdp_gaussian(sensitivity: float, sigma: float, orders: Sequence[int] = ORDERS) -> np.ndarray:
    a = np.asarray(orders, dtype=np.float64)
    return a * sensitivity ** 2 / (2.0 * sigma ** 2)


def rdp_skellam(l2: float, l1: float, variance: float, orders: Sequence[int] = ORDERS) -> np.ndarray:
    a = np.asarray(orders, dtype=np.float64)
    mu = float(variance)
    lead = a * l2 ** 2 / (2.0 * mu)
    corr = np.minimum(((2.0 * a - 1.0) * l2 ** 2 + 6.0 * l1) / (4.0 * mu ** 2), 3.0 * l1 / (2.0 * mu))
    return lead + corr


def epsilon_from_rdp(rdp: np.ndarray, delta: float, orders: Sequence[int] = ORDERS) -> Tuple[float, int]:
    a = np.asarray(orders, dtype=np.float64)
    rdp = np.asarray(rdp, dtype=np.float64)
    eps = rdp + np.log((a - 1.0) / a) - (math.log(delta) + np.log(a)) / (a - 1.0)
    i = int(np.argmin(eps))
    return max(0.0, float(eps[i])), int(orders[i])


def honest_noise_cohort(min_cohort: int, n_clients: int, corruption_fraction: float) -> int:
    corrupt = int(math.ceil(corruption_fraction * n_clients))
    return max(1, int(min_cohort) - corrupt)


def default_indicator_std(noise_cohort: int) -> float:
    return max(1.0, noise_cohort / 20.0)


def rounding_norm_bound(scale: float, clip: float, dim: int, beta: float = ROUNDING_BETA) -> float:
    a = scale * clip
    deterministic = (a + math.sqrt(dim) / 2.0) ** 2
    probabilistic = a ** 2 + dim / 4.0 + math.sqrt(2.0 * math.log(1.0 / beta)) * (a + math.sqrt(dim / 2.0))
    return math.sqrt(min(deterministic, probabilistic))


def sensitivity(scale: float, clip: float, dim: int) -> Tuple[float, float]:
    l2 = rounding_norm_bound(scale, clip, dim)
    return l2, min(math.sqrt(dim) * l2, l2 ** 2)


def noisy_scale(modulus: int, n_clients: int, clip: float, noise_multiplier: float = 0.0,
                noise_cohort: int = 1, tail: float = 8.0) -> float:
    n = max(int(n_clients), 1)
    c = max(float(clip), 1e-12)
    headroom = (modulus // 2) - 1 - n
    noise_std = noise_multiplier * c * math.sqrt(n / max(noise_cohort, 1))
    return max(1.0, math.floor(headroom / (n * c + tail * noise_std)))


def skellam_round_rdp(scale: float, clip: float, dim: int, noise_multiplier: float,
                      indicator_std: float = 0.0, orders: Sequence[int] = ORDERS) -> np.ndarray:
    l2, l1 = sensitivity(scale, clip, dim)
    variance = (noise_multiplier * scale * clip) ** 2
    rdp = rdp_skellam(l2, l1, variance, orders)
    if indicator_std > 0:
        rdp = rdp + rdp_skellam(1.0, 1.0, indicator_std ** 2, orders)
    return rdp


def distributed_epsilon(noise_multiplier: float, *, clip: float, n_clients: int, noise_cohort: int,
                        dim: int, rounds: int, delta: float = DEFAULT_DELTA,
                        indicator_std: float = 0.0, modulus: int = 1 << 32, tail: float = 8.0) -> float:
    if noise_multiplier <= 0:
        return math.inf
    s = noisy_scale(modulus, n_clients, clip, noise_multiplier, noise_cohort, tail)
    rdp = rounds * skellam_round_rdp(s, clip, dim, noise_multiplier, indicator_std)
    return epsilon_from_rdp(rdp, delta)[0]


def calibrate_noise(epsilon_of: Callable[[float], float], target_epsilon: float,
                    lo: float = 1e-3, hi: float = 1e3, iters: int = 80) -> float:
    if target_epsilon <= 0:
        raise ValueError("target epsilon must be positive")
    if epsilon_of(hi) > target_epsilon:
        raise ValueError(f"epsilon {target_epsilon} unreachable even with noise multiplier {hi}")
    if epsilon_of(lo) <= target_epsilon:
        return lo
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if epsilon_of(mid) <= target_epsilon:
            hi = mid
        else:
            lo = mid
    return hi


def signed_mod(value: int, modulus: int = 1 << 32) -> int:
    value = int(value) % modulus
    return value - modulus if value >= modulus // 2 else value


class PrivacyAccountant:
    def __init__(self, delta: float = DEFAULT_DELTA, orders: Sequence[int] = ORDERS) -> None:
        self.delta = delta
        self.orders = tuple(orders)
        self.rdp = np.zeros(len(self.orders))
        self.rounds = 0

    def spend(self, rdp: Optional[np.ndarray]) -> float:
        if rdp is not None:
            self.rdp = self.rdp + np.asarray(rdp, dtype=np.float64)
            self.rounds += 1
        return self.epsilon

    @property
    def epsilon(self) -> float:
        if not self.rdp.any():
            return 0.0
        return epsilon_from_rdp(self.rdp, self.delta, self.orders)[0]
