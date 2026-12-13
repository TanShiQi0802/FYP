from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional
import numpy as np
from vanguard_fl.privacy import PrivacyAccountant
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


def round_aborts(alive: np.ndarray, adj: np.ndarray, threshold: int, min_cohort: int = 0,
                 min_survival_fraction: float = 0.0) -> np.ndarray:
    n = alive.shape[1]
    s = alive.sum(axis=1)
    live_nb = alive[:, adj].sum(axis=2)
    short = live_nb < threshold
    bad = (alive & short) | (~alive & short & (live_nb > 0))
    aborted = bad.any(axis=1) | (s == 0)
    aborted |= (s < min_cohort) | (s < min_survival_fraction * n)
    return aborted


def abort_rate(setup: Setup, dropout: float, trials: int = 2000, *, admission: bool = True, seed: int = 0,
               batch: int = 64) -> float:
    if not setup.baseline.secure:
        return 0.0
    adj = neighbour_index(setup)
    rng = np.random.default_rng(seed)
    min_cohort = setup.min_cohort if admission else 0
    lam = setup.min_survival_fraction if admission else 0.0
    batch = max(1, min(batch, int(5e7 // max(adj.size, 1))))
    aborted = 0
    done = 0
    while done < trials:
        b = min(batch, trials - done)
        alive = rng.random((b, setup.n_clients)) >= dropout
        aborted += int(round_aborts(alive, adj, setup.threshold, min_cohort, lam).sum())
        done += b
    return aborted / trials


@dataclass
class AttackResult:
    attack: str
    outcome: str
    detail: str = ""
    cosine: Optional[float] = None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def isolation_attack(setup: Setup, victim: int = 7, dim: int = 120, seed: int = 0,
                     noise_multiplier: float = 1.0) -> AttackResult:
    name = "isolation (declare all but one dropped)"
    if not setup.baseline.secure:
        return AttackResult(name, "n/a", "no masking: the server already sees every update")
    n = setup.n_clients
    h = make_harness(setup, list(range(n)), public_randomness(), sparsity=1.0, clip=1.0,
                     noise_multiplier=noise_multiplier)
    rng = np.random.default_rng(seed)
    grads = {i: rng.normal(0, 0.03, dim) for i in range(n)}
    weights = rng.normal(0, 1, dim).astype(np.float32)
    setup_msg = h.server.open_round([c.advertise(1) for c in h.clients], 1)
    outbox = []
    for c in h.clients:
        outbox.extend(c.on_setup(setup_msg))
    for cid, msgs in h.server.route_shares(outbox).items():
        h.clients[cid].on_shares(msgs, setup_msg)
    broadcast = h.server.broadcast_model(weights, 1.0)
    payloads = [c.compute_payload(broadcast, grads[c.id], h.quantizer, 1.0) for c in h.clients]
    h.server.collect(payloads)
    h.server.accepted = {victim: h.server.accepted[victim]}
    ann = h.server.announce_roster()

    releases, refused = [], 0
    for c in h.clients:
        try:
            releases.append(c.on_roster(ann))
        except ProtocolViolation:
            refused += 1
    res = h.server.aggregate(releases, h.quantizer)
    if not res.ok:
        return AttackResult(name, "blocked", f"{refused}/{n} clients refused; round aborted")
    cos = _cosine(res.aggregate, clip_l2(grads[victim], 1.0)[0])
    if cos > 0.99:
        return AttackResult(name, "succeeded", "victim's update recovered", cos)
    return AttackResult(name, "blocked", "shares released, but the DP noise hides the update", cos)


def _tampered_setup(setup: Setup, tamper: Callable) -> AttackResult:
    n = setup.n_clients
    h = make_harness(setup, list(range(n)), public_randomness(), sparsity=1.0, clip=1.0, noise_multiplier=1.0)
    tamper(h.server)
    setup_msg = h.server.open_round([c.advertise(1) for c in h.clients], 1)
    try:
        h.clients[0].on_setup(setup_msg)
    except ProtocolViolation as exc:
        return AttackResult("", "blocked", str(exc))
    return AttackResult("", "succeeded", "clients accepted the server's parameters")


def chosen_beacon_attack(setup: Setup) -> AttackResult:
    name = "server-chosen beacon (graph grinding)"
    if not setup.baseline.secure:
        return AttackResult(name, "n/a", "no graph to grind")

    def tamper(server):
        server.beacon_source = None
        server.fixed_beacon = b"\x99" * 32

    res = _tampered_setup(setup, tamper)
    res.attack = name
    return res


def low_threshold_attack(setup: Setup, forced_threshold: int = 2) -> AttackResult:
    name = f"low threshold (server announces t={forced_threshold})"
    if not setup.baseline.secure:
        return AttackResult(name, "n/a", "no secret sharing")

    def tamper(server):
        server.threshold = forced_threshold

    res = _tampered_setup(setup, tamper)
    res.attack = name
    return res


def lowered_cohort_attack(setup: Setup, forced_cohort: int = 1) -> AttackResult:
    name = f"lowered minimum cohort (server announces L={forced_cohort})"
    if not setup.baseline.secure:
        return AttackResult(name, "n/a", "no admission control to lower")

    def tamper(server):
        server.min_cohort = forced_cohort
        server.min_survival_fraction = 0.0

    res = _tampered_setup(setup, tamper)
    res.attack = name
    return res


ATTACKS: Dict[str, Callable[[Setup], AttackResult]] = {
    "isolation": isolation_attack,
    "chosen_beacon": chosen_beacon_attack,
    "low_threshold": low_threshold_attack,
    "lowered_cohort": lowered_cohort_attack,
}


def differencing_attack(setup: Setup, *, pairs: int = 10, victim: int = 0, dim: int = 200,
                        update_scale: float = 0.02, retrain_noise: float = 0.005, noise_multiplier: float = 1.0,
                        seed: int = 0, delta: float = 1e-5) -> List[Dict[str, float]]:
    n = setup.n_clients
    ids = list(range(n))
    h = make_harness(setup, ids, public_randomness(b"diff"), sparsity=1.0, clip=1.0,
                     noise_multiplier=noise_multiplier)
    rng = np.random.default_rng(seed)
    base = {i: rng.normal(0, update_scale, dim) for i in ids}
    truth = clip_l2(base[victim], 1.0)[0]
    weights = np.zeros(dim, dtype=np.float32)
    accountant = PrivacyAccountant(delta)
    total = np.zeros(dim)
    used = 0
    rows = []
    for p in range(1, pairs + 1):
        aggs = []
        for r, dropped in ((2 * p - 1, {victim}), (2 * p, set())):
            grads = {i: base[i] + rng.normal(0, retrain_noise, dim) for i in ids}
            h.quantizer.refresh(clip=1.0, n_clients=n)
            res = h.driver.run(r, weights, lambda i: grads[i], h.quantizer, 1.0, drop_before_payload=dropped)
            accountant.spend(h.round_rdp(dim) if res.ok else None)
            aggs.append(res.aggregate if res.ok else None)
        if aggs[0] is not None and aggs[1] is not None:
            total += aggs[1] - aggs[0]
            used += 1
        est = total / max(used, 1)
        rows.append({"pairs": p, "pairs_used": used, "cosine": _cosine(est, truth) if used else float("nan"),
                     "relative_error": float(np.linalg.norm(est - truth) / np.linalg.norm(truth)) if used else float("nan"),
                     "epsilon": accountant.epsilon})
    return rows
