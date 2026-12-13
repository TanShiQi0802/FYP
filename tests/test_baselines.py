import math

import numpy as np

from _harness import raises
from comparison import Infeasible, make_harness, mean_rule_parameters, resolve
from comparison.dp import calibrate_for_epsilon, local_epsilon
from comparison.engine import ComparisonEngine
from comparison.security import (abort_rate, chosen_beacon_attack, differencing_attack, isolation_attack,
                                 low_threshold_attack, lowered_cohort_attack, neighbour_index, public_randomness,
                                 round_aborts)
from vanguard_fl.config import recommend_parameters
from vanguard_fl.privacy import calibrate_noise
from vanguard_fl.protocol.beacon import randk_seed
from vanguard_fl.protocol.quantize import clip_l2
from vanguard_fl.protocol.sparsify import plan

DIM = 400
GAMMA = 0.2


def _round(label, n=24, sparsity=0.5, z=1.0, dropped=(), seed=0, dim=DIM):
    setup = resolve(label, n, 0.0)
    h = make_harness(setup, list(range(n)), public_randomness(b"test"), sparsity=sparsity, clip=1.0,
                     noise_multiplier=z)
    rng = np.random.default_rng(seed)
    grads = {i: rng.normal(0, 0.03, dim) for i in range(n)}
    res = h.driver.run(1, rng.normal(0, 1, dim).astype(np.float32), lambda i: grads[i], h.quantizer, 1.0,
                       drop_before_payload=set(dropped))
    idx, _ = plan(dim, sparsity, randk_seed(h.beacon(), 1), 1)
    want = sum(clip_l2(grads[i], 1.0)[0][idx] for i in range(n) if i not in set(dropped))
    return setup, h, res, want


def _pinned(label, n=24, k=20, t=6):
    s = resolve(label, n, 0.0)
    s.degree, s.threshold, s.client_corruption = k, t, 0.0
    return s


def test_b1_is_the_complete_graph_with_a_majority_threshold():
    s = resolve("B1", 100, 0.1)
    assert (s.degree, s.threshold) == (99, 50)


def test_b2_uses_the_mean_rule_and_is_exposed():
    s = resolve("B2", 100, 0.1)
    assert s.threshold == math.floor(GAMMA * s.degree) + 1
    assert s.beacon == "server" and s.min_cohort == 0 and s.client_corruption == 0.0
    assert s.exposure_probability() > 0.25
    assert (s.degree * s.n_clients) % 2 == 0


def test_b3_and_b4_use_the_tail_bound_search():
    for label in ("B3", "B4"):
        s = resolve(label, 100, 0.1)
        assert (s.degree, s.threshold) == recommend_parameters(100, 0.1)
        assert s.exposure_probability() <= 1e-6 / 100


def test_infeasible_settings_raise_rather_than_weaken():
    with raises(Infeasible):
        resolve("B3", 100, 0.3)
    with raises(Infeasible):
        mean_rule_parameters(10, 0.9)


def test_noise_free_baselines_match_the_plaintext_sum():
    for label in ("B0", "B1", "B2", "B3"):
        _, h, res, want = _round(label)
        assert res.ok, (label, res.reason)
        tol = 1e-5 if label == "B0" else res.n_included / h.quantizer.scale
        assert np.abs(res.aggregate - want).max() <= tol, label


def test_noise_free_baselines_survive_dropout():
    for label in ("B0", "B1", "B2"):
        _, _, res, want = _round(label, dropped={3, 11})
        assert res.ok and res.n_included == 22, (label, res.reason)
        assert np.abs(res.aggregate - want).max() < 1e-5, label


def test_b4_noise_has_the_calibrated_std():
    _, h, res, want = _round("B4", z=1.0, sparsity=1.0, dim=4000)
    err = res.aggregate - want
    expected = h.quantizer.aggregate_noise_std(res.n_included)
    assert res.ok
    assert 0.9 * expected < err.std() < 1.1 * expected


def test_local_dp_is_about_sqrt_n_noisier_at_the_same_multiplier():
    _, _, r4, w4 = _round("B4", z=1.0, sparsity=1.0, dim=4000)
    _, _, r5, w5 = _round("B5", z=1.0, sparsity=1.0, dim=4000)
    s4, s5 = (r4.aggregate - w4).std(), (r5.aggregate - w5).std()
    assert 0.9 * math.sqrt(24) < s5 < 1.1 * math.sqrt(24)
    assert s5 > 2 * s4


def test_local_dp_calibration_inverts_its_accountant():
    for target in (1.0, 4.0, 8.0):
        z = calibrate_noise(lambda z: local_epsilon(z, rounds=20), target)
        assert abs(local_epsilon(z, rounds=20) - target) < 1e-3 * target


def test_matched_epsilon_runs_end_at_the_same_epsilon():
    n, rounds, target = 24, 5, 4.0
    rng = np.random.default_rng(0)
    goal = {i: rng.normal(0.3, 0.1, DIM) for i in range(n)}
    final = {}
    for label in ("B4", "B5"):
        setup = resolve(label, n, 0.0)
        z = calibrate_for_epsilon(setup, target, rounds=rounds, delta=1e-5, dim=DIM, sparsity=0.5, clip=1.0)
        eng = ComparisonEngine(label, list(range(n)), DIM, sparsity=0.5, clip=1.0, noise_multiplier=z,
                               beacon_provider=public_randomness())
        w = np.zeros(DIM)
        for r in range(1, rounds + 1):
            deltas = {c: eng.with_residual(c, 0.5 * (goal[c] - w)) for c in range(n)}
            log, w2 = eng.run_round(r, w, deltas, set(), set())
            w = w2 if w2 is not None else w
        final[label] = log.epsilon
    assert abs(final["B4"] - target) < 0.01 * target
    assert abs(final["B5"] - target) < 0.01 * target


def test_plain_and_secure_training_follow_the_same_trajectory():
    n = 24
    rng = np.random.default_rng(2)
    goal = {i: rng.normal(0.02, 0.01, DIM) for i in range(n)}
    target = np.mean(list(goal.values()), axis=0)
    paths = {}
    for label in ("B0", "B3"):
        eng = ComparisonEngine(label, list(range(n)), DIM, sparsity=0.5, clip=1.0,
                               beacon_provider=public_randomness(), error_feedback=False)
        w = np.zeros(DIM)
        paths[label] = []
        for r in range(1, 11):
            deltas = {c: eng.with_residual(c, 0.5 * (goal[c] - w)) for c in range(n)}
            _, w = eng.run_round(r, w, deltas, set(), set())
            paths[label].append(w)
        assert np.linalg.norm(w - target) < 0.15 * np.linalg.norm(target), label
        assert eng.epsilon == 0.0
    for a, b in zip(paths["B0"], paths["B3"]):
        assert np.abs(a - b).max() < 1e-5


def test_b4_with_quantile_clipping_moves_the_clip_and_spends_budget_on_the_indicator():
    n = 24
    eng = ComparisonEngine("B4", list(range(n)), DIM, clip=0.05, clip_strategy="quantile", noise_multiplier=1.0,
                           indicator_std=4.0, beacon_provider=public_randomness())
    fixed = ComparisonEngine("B4", list(range(n)), DIM, clip=0.05, clip_strategy="fixed", noise_multiplier=1.0,
                             beacon_provider=public_randomness())
    rng = np.random.default_rng(1)
    for e in (eng, fixed):
        w = np.zeros(DIM)
        for r in range(1, 4):
            deltas = {c: rng.normal(0, 0.02, DIM) for c in range(n)}
            _, w = e.run_round(r, w, deltas, set(), set())
    assert eng.clipper.clip != 0.05 and fixed.clipper.clip == 0.05
    assert eng.epsilon > fixed.epsilon


def test_local_dp_refuses_the_quantile_clip():
    with raises(ValueError):
        ComparisonEngine("B5", list(range(24)), DIM, clip_strategy="quantile", noise_multiplier=1.0)


def test_attacks_succeed_against_b2_and_fail_against_b3_and_b4():
    b2 = resolve("B2", 24, 0.0)
    iso = isolation_attack(b2)
    assert iso.outcome == "succeeded" and iso.cosine > 0.999999
    for attack in (chosen_beacon_attack, low_threshold_attack, lowered_cohort_attack):
        assert attack(b2).outcome == "succeeded", attack.__name__
    for label in ("B3", "B4"):
        s = resolve(label, 24, 0.0)
        for attack in (isolation_attack, chosen_beacon_attack, low_threshold_attack, lowered_cohort_attack):
            assert attack(s).outcome == "blocked", (label, attack.__name__)


def test_noise_defeats_cross_round_differencing():
    plain = differencing_attack(_pinned("B3"), pairs=6, dim=100)
    noised = differencing_attack(_pinned("B4"), pairs=6, dim=100)
    assert plain[-1]["cosine"] > 0.8 and plain[-1]["cosine"] > plain[0]["cosine"]
    assert noised[-1]["cosine"] < 0.3
    assert noised[-1]["epsilon"] > noised[0]["epsilon"] > 0 and plain[-1]["epsilon"] == 0.0


def test_abort_predicate_agrees_with_the_real_protocol():
    n, k, t = 20, 6, 5
    s = resolve("B3", n, 0.0)
    s.degree, s.threshold, s.client_corruption = k, t, 0.0
    s.min_cohort, s.min_survival_fraction = 0, 0.0
    adj = neighbour_index(s, beacon=b"\x11" * 32)
    rng = np.random.default_rng(3)
    grads = {i: rng.normal(0, 0.03, 30) for i in range(n)}
    seen = set()
    for _ in range(12):
        dropped = set(rng.choice(n, size=int(rng.integers(1, 6)), replace=False).tolist())
        alive = np.array([[i not in dropped for i in range(n)]])
        predicted_abort = bool(round_aborts(alive, adj, t)[0])
        h = make_harness(s, list(range(n)), lambda r: b"", sparsity=1.0, clip=1.0)
        h.server.beacon_source = None
        h.server.fixed_beacon = b"\x11" * 32
        for c in h.clients:
            c.beacon_source = None
        res = h.driver.run(1, np.zeros(30, dtype=np.float32), lambda i: grads[i], h.quantizer, 1.0,
                           drop_before_payload=dropped)
        assert res.ok == (not predicted_abort), (sorted(dropped), res.reason)
        seen.add(res.ok)
    assert seen == {True, False}


def test_abort_rate_rises_with_dropout_and_plain_rounds_never_abort():
    s = resolve("B3", 100, 0.1)
    assert abort_rate(s, 0.05, 300) == 0.0 and abort_rate(s, 0.4, 300) > 0.5
    assert abort_rate(resolve("B0", 100, 0.1), 0.4, 10) == 0.0
