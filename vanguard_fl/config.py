from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class ProtocolConfig:
    n_clients: int = 100

    degree: Optional[int] = None
    degree_constant: float = 4.0
    threshold: Optional[int] = None
    threshold_ratio: float = 0.5

    sparsity: float = 1.0
    clip: float = 1.0
    clip_strategy: str = "quantile"
    clip_target_quantile: float = 0.5
    clip_lr: float = 0.2
    clip_decay: float = 0.99

    dropout_rate: float = 0.0
    late_dropout_rate: float = 0.0

    corruption_fraction: float = 0.2
    failure_prob: float = 1e-6
    min_cohort: Optional[int] = None
    min_survival_fraction: float = 0.5

    beacon_source: str = "external"

    modulus: int = 1<<32

    noise_multiplier: float = 0.0
    target_epsilon: Optional[float] = None
    delta: float = 1e-5
    indicator_std: Optional[float] = None

    seed: int = 0

    def resolved_min_cohort(self) -> int:
        if self.min_cohort is not None:
            return self.min_cohort
        return default_min_cohort(self.n_clients)

    @property
    def private(self) -> bool:
        return self.noise_multiplier > 0 or self.target_epsilon is not None

    @property
    def send_indicator(self) -> bool:
        return self.clip_strategy == "quantile"

    def resolved_noise_cohort(self) -> int:
        from .privacy import honest_noise_cohort
        return honest_noise_cohort(self.resolved_min_cohort(), self.n_clients, self.corruption_fraction)

    def resolved_indicator_std(self) -> float:
        from .privacy import default_indicator_std
        if not (self.private and self.send_indicator):
            return 0.0
        if self.indicator_std is not None:
            return self.indicator_std
        return default_indicator_std(self.resolved_noise_cohort())

    def resolved_noise_multiplier(self, dim: int, rounds: Optional[int] = None) -> float:
        from .privacy import calibrate_noise, distributed_epsilon
        if self.target_epsilon is None:
            return self.noise_multiplier
        if rounds is None:
            raise ValueError("calibrating to a target epsilon needs the number of rounds")
        sent = max(1, int(round(dim * float(self.sparsity))))
        return calibrate_noise(lambda z: distributed_epsilon(
            z, clip=self.clip, n_clients=self.n_clients, noise_cohort=self.resolved_noise_cohort(),
            dim=sent, rounds=rounds, delta=self.delta, indicator_std=self.resolved_indicator_std(),
            modulus=self.modulus), self.target_epsilon)

    def resolved_degree(self) -> int:
        from .protocol.topology import recommended_degree
        if self.degree is not None:
            return min(self.degree, self.n_clients - 1)
        return recommended_degree(self.n_clients, self.degree_constant)

    def resolved_threshold(self) -> int:
        k = self.resolved_degree()
        if self.threshold is not None:
            t = self.threshold
        else:
            t = int(math.ceil(self.threshold_ratio * k))
        return max(2, min(t, k))

    def safety_report(self) -> list[str]:
        warnings: list[str] = []
        k, t = self.resolved_degree(), self.resolved_threshold()
        survive = (1 - self.dropout_rate) * (1 - self.late_dropout_rate)
        expected_live = k * survive
        if expected_live < t:
            warnings.append(
                f"expected live neighbours {expected_live:.1f} < threshold {t}: "
                f"rounds will abort. Raise degree or lower threshold_ratio."
            )
        elif expected_live < t + math.sqrt(max(k * survive * (1 - survive), 1e-9)) * 3:
            warnings.append(
                f"expected live neighbours {expected_live:.1f} is within 3 sigma of "
                f"threshold {t}: expect occasional aborts."
            )

        if t <= k//2 and self.dropout_rate == 0:
            warnings.append(
                f"threshold {t} <= degree/2: a coalition of that many neighbours "
                f"can reconstruct a client's seeds on its own."
            )

        return warnings

def default_min_cohort(n_clients: int) -> int:
    return max(10, int(math.ceil(0.5 * n_clients)))

def binom_below(k: int, t: int, p: float) -> float:
    from math import comb
    return sum(comb(k, i) * p**i *(1 - p)**(k - i) for i in range(max(t, 0)))

def binom_at_least(k: int, t: int, p: float) -> float:
    from math import comb
    if t > k:
        return 0.0
    return sum(comb(k, i) * p**i *(1 - p)**(k - i) for i in range(max(t, 0), k + 1))

def privacy_threshold_floor(degree: int, n_clients: int, corruption_fraction: float = 0.2, failure_prob: float = 1e-6) -> int:
    if corruption_fraction <= 0.0:
        return 1
    per_client = failure_prob / max(n_clients, 1)
    for t in range(1, degree+1):
        if binom_at_least(degree, t, corruption_fraction) <= per_client:
            return t
    return degree + 1

def degree_floor(n_clients: int, corruption_fraction: float = 0.2, failure_prob: float = 1e-6) -> int:
    from math import ceil, log
    if corruption_fraction <= 0.0:
        return 1
    per_client = failure_prob / max(n_clients, 1)
    return max(1, int(ceil(log(per_client) / log(corruption_fraction))))

def recommend_parameters(n_clients: int, dropout_rate: float, corruption_fraction: float = 0.2, failure_prob: float = 1e-6, max_degree: int | None = None, min_degree: int | None = None, failure_prob_privacy: float | None = None) -> tuple[int, int]:
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")
    eps_p = failure_prob if failure_prob_privacy is None else failure_prob_privacy
    survival = 1.0  - dropout_rate
    limit = max_degree or (n_clients - 1)
    per_client_r = failure_prob / max(n_clients, 1)
    per_client_p = eps_p / max(n_clients, 1)

    floor = min_degree if min_degree is not None else degree_floor(n_clients, corruption_fraction, eps_p)
    floor = max(1, min(floor, limit))

    for k in range(floor, limit + 1):
        for t in range(1, k+1):
            if (binom_below(k, t, survival)) <= per_client_r and binom_at_least(k, t, corruption_fraction) <= per_client_p:
                return k, t
    raise ValueError(
        f"no (degree, threshold) up to {limit} tolerates {dropout_rate:.0%} dropout "
        f"with {corruption_fraction:.0%} corruption among {n_clients} clients"
    )

def feasibility_map(n_values, dropout_values, corruption_fraction: float = 0.2, failure_prob: float = 1e-6) -> dict:
    out = {}
    for n in n_values:
        for d in dropout_values:
            try:
                out[(n, d)] = recommend_parameters(n, d, corruption_fraction=corruption_fraction, failure_prob=failure_prob)

            except ValueError:
                out[(n, d)] = None
    return out 