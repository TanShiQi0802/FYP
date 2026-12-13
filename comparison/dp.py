from __future__ import annotations
import math
from typing import Sequence
import numpy as np
from vanguard_fl.privacy import (ORDERS, DEFAULT_DELTA, calibrate_noise, distributed_epsilon,
                                 epsilon_from_rdp, honest_noise_cohort, rdp_gaussian)
from .baselines import Setup


def sent_dim(dim: int, sparsity: float) -> int:
    return max(1, int(round(dim * float(sparsity))))


def gaussian_round_rdp(noise_multiplier: float, orders: Sequence[int] = ORDERS) -> np.ndarray:
    return rdp_gaussian(1.0, noise_multiplier, orders)


def local_epsilon(noise_multiplier: float, *, rounds: int, delta: float = DEFAULT_DELTA) -> float:
    if noise_multiplier <= 0:
        return math.inf
    return epsilon_from_rdp(rounds * gaussian_round_rdp(noise_multiplier), delta)[0]


def noise_cohort(setup: Setup) -> int:
    return honest_noise_cohort(setup.min_cohort, setup.n_clients, setup.corruption_fraction)


def calibrate_for_epsilon(setup: Setup, target_epsilon: float, *, rounds: int, delta: float, dim: int,
                          sparsity: float, clip: float, indicator_std: float = 0.0,
                          modulus: int = 1 << 32) -> float:
    privacy = setup.baseline.privacy
    k = sent_dim(dim, sparsity)
    if privacy == "distributed":
        cohort = noise_cohort(setup)
        return calibrate_noise(lambda z: distributed_epsilon(
            z, clip=clip, n_clients=setup.n_clients, noise_cohort=cohort, dim=k, rounds=rounds,
            delta=delta, indicator_std=indicator_std, modulus=modulus), target_epsilon)
    if privacy == "local":
        return calibrate_noise(lambda z: local_epsilon(z, rounds=rounds, delta=delta), target_epsilon)
    raise ValueError(f"{setup.label} adds no DP noise")
