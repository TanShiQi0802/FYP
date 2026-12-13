from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from vanguard_fl.config import binom_at_least, binom_below, default_min_cohort, recommend_parameters
from vanguard_fl.protocol.beacon import ExternalBeacon
from vanguard_fl.protocol.client import Client
from vanguard_fl.protocol.server import Server
from vanguard_fl.protocol.topology import recommended_degree


@dataclass(frozen=True)
class Baseline:
    label: str
    name: str
    secure: bool
    privacy: str
    summary: str


BASELINES: Dict[str, Baseline] = {
    "B0": Baseline("B0", "Plain FedAvg", False, "none",
                   "No masking: the server sees every clipped, sparsified update."),
    "B1": Baseline("B1", "Bonawitz 2017 (complete graph)", True, "none",
                   "Every client masks with every other client (k = N - 1), threshold = majority of neighbours."),
    "B2": Baseline("B2", "Bell 2020 style (mean-rule threshold)", True, "none",
                   "O(log N) k-regular graph, mean-based threshold t > gamma * k, server-chosen beacon, no admission control."),
    "B3": Baseline("B3", "Vanguard-FL (no DP)", True, "none",
                   "Tail-bound (k, t), public beacon, client floors and admission control."),
    "B4": Baseline("B4", "Vanguard-FL + distributed DP", True, "distributed",
                   "B3 plus Skellam noise added inside the mask."),
    "B5": Baseline("B5", "Local DP (Gaussian)", False, "local",
                   "Each client adds Gaussian noise to its own update; no secure aggregation."),
}

ALL_LABELS: Tuple[str, ...] = tuple(BASELINES)


class Infeasible(ValueError):
    pass


@dataclass
class Setup:
    baseline: Baseline
    n_clients: int
    dropout: float
    corruption_fraction: float
    degree: int = 0
    threshold: int = 0
    min_cohort: int = 0
    min_survival_fraction: float = 0.0
    client_corruption: float = 0.0
    beacon: str = "external"
    rule: str = ""

    @property
    def label(self) -> str:
        return self.baseline.label

    def exposure_probability(self) -> Optional[float]:
        if not self.baseline.secure:
            return None
        return binom_at_least(self.degree, self.threshold, self.corruption_fraction)

    def robustness_failure(self, dropout: Optional[float] = None) -> Optional[float]:
        if not self.baseline.secure:
            return None
        d = self.dropout if dropout is None else dropout
        return binom_below(self.degree, self.threshold, 1.0 - d)


def mean_rule_parameters(n_clients: int, dropout: float, corruption_fraction: float = 0.2,
                         failure_prob: float = 1e-6) -> Tuple[int, int]:
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    per_client = failure_prob / max(n_clients, 1)
    for k in range(recommended_degree(n_clients), n_clients):
        if (k * n_clients) % 2:
            continue
        t = int(math.floor(corruption_fraction * k)) + 1
        if t <= k and binom_below(k, t, 1.0 - dropout) <= per_client:
            return k, t
    raise Infeasible(f"mean rule: no degree below {n_clients} tolerates {dropout:.0%} dropout")


def resolve(label: str, n_clients: int, dropout: float = 0.0, corruption_fraction: float = 0.2,
            failure_prob: float = 1e-6) -> Setup:
    if label not in BASELINES:
        raise KeyError(f"unknown baseline {label!r}; choose from {', '.join(BASELINES)}")
    b = BASELINES[label]
    s = Setup(b, n_clients, dropout, corruption_fraction)

    if not b.secure:
        s.rule = "no secure aggregation"
        return s

    if label == "B1":
        s.degree = n_clients - 1
        s.threshold = s.degree // 2 + 1
        s.min_cohort = default_min_cohort(n_clients)
        s.min_survival_fraction = 0.5
        s.client_corruption = 0.0
        s.beacon = "external"
        s.rule = "complete graph, t = majority of neighbours"
        return s

    if label == "B2":
        s.degree, s.threshold = mean_rule_parameters(n_clients, dropout, corruption_fraction, failure_prob)
        s.min_cohort = 0
        s.min_survival_fraction = 0.0
        s.client_corruption = 0.0
        s.beacon = "server"
        s.rule = "mean rule t > gamma * k"
        return s

    try:
        s.degree, s.threshold = recommend_parameters(n_clients, dropout,
                                                     corruption_fraction=corruption_fraction,
                                                     failure_prob=failure_prob)
    except ValueError as exc:
        raise Infeasible(str(exc)) from None
    s.min_cohort = default_min_cohort(n_clients)
    s.min_survival_fraction = 0.5
    s.client_corruption = corruption_fraction
    s.beacon = "external"
    s.rule = "tail bounds"
    return s


def build_protocol(setup: Setup, client_ids: Sequence[int], beacon_provider: Callable[[int], bytes], *,
                   failure_prob: float = 1e-6) -> Tuple[Server, List[Client]]:
    if not setup.baseline.secure:
        raise ValueError(f"{setup.label} does not use secure aggregation")
    if setup.beacon == "external":
        source = ExternalBeacon(beacon_provider)
        server = Server(setup.degree, setup.threshold, beacon_source=source, min_cohort=setup.min_cohort,
                        min_survival_fraction=setup.min_survival_fraction)
        client_source = source
    else:
        server = Server(setup.degree, setup.threshold, fixed_beacon=None, beacon_source=None,
                        min_cohort=setup.min_cohort, min_survival_fraction=setup.min_survival_fraction)
        client_source = None
    clients = [Client(cid, server.signing.public_bytes, beacon_source=client_source,
                      corruption_fraction=setup.client_corruption, failure_prob=failure_prob,
                      min_cohort=setup.min_cohort, min_survival_fraction=setup.min_survival_fraction)
               for cid in client_ids]
    return server, clients
