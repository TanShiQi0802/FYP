from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, Optional
import numpy as np
from vanguard_fl.protocol.client import ProtocolViolation
from vanguard_fl.protocol.quantize import clip_l2
from vanguard_fl.protocol.topology import Topology
from .baselines import Setup
from .harness import make_harness

def public_randomness(tag: bytes = b"compare") -> Callable[[int], bytes]:
    return lambda r: hashlib.sha256(tag + b"|" + int(r).to_bytes(8, "big")).digest()

def neighbour_index(setup: Setup, beacon: bytes = b"\x42" * 32) -> np.ndarray:
    roster = list(range(setup.n_clients))
    topo = Topology(roster, beacon, setup.degree)
    return np.array([topo.neighbors(c) for c in roster], dtype=np.int64)

def round_aborts(alive: np.ndarray, adj: np.ndarray, threshold: int, min_cohort: int = 0, min_survival_fraction: float = 0.0) -> np.ndarray:
    n = alive.shape[1]
    s = alive.sum(axis=1)
    live_nb = alive[:, adj].sum(axis=2)
    short = live_nb < threshold
    bad = (alive & short) | (~alive & short & (live_nb > 0))
    aborted = bad.any(axis=1) | (s == 0)
    aborted |= (s < min_cohort) | (s < min_survival_fraction * n)
    return aborted

def abort_rate(setup: Setup, dropout: float, trials: int = 2000, *,
               admission: bool = True, seed: int = 0, batch: int = 64) -> float:
    if not setup.baseline.secure:
        return 0.0
    adj = neighbour_index(setup)
    rng = np.random.default_rng(seed)
    lam = setup.min_survival_fraction if admission else 0.0
    L = setup.min_cohort if admission else 0.0
    batch = max(1, (min(batch, int(5e7 // max(adj.size, 1)))))
    aborted = 0
    done = 0
    while done < trials:
        b = min(batch, trials - done)
        alive = rng.random((b, setup.n_clients)) >= dropout
        aborted += int(round_aborts(alive, adj, setup.threshold, L, lam).sum())
    return aborted / trials

@dataclass
class AttackResults:
    attack: str
    outcome: str
    detail: str = ""
    cosine: Optional[float] = None


