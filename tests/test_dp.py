import math

import numpy as np

from _harness import raises
from vanguard_fl.config import ProtocolConfig
from vanguard_fl.privacy import (PrivacyAccountant, calibrate_noise, distributed_epsilon, epsilon_from_rdp,
                                 honest_noise_cohort, noise_rng, noisy_scale, rdp_gaussian, rdp_skellam,
                                 rounding_norm_bound, sample_skellam, signed_mod)
from vanguard_fl.protocol.client import Client, ProtocolViolation
from vanguard_fl.protocol.quantize import Quantizer, clip_l2
from vanguard_fl.protocol.round import SecureAggregationRound
from vanguard_fl.protocol.server import Server

N = 24
FIXTURE = (20, 6)
BEACON = b"\x11" * 32


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _exact_gaussian_epsilon(sigma, delta):
    def d(e):
        return _phi(1 / (2 * sigma) - e * sigma) - math.exp(e) * _phi(-1 / (2 * sigma) - e * sigma)
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if d(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def _dp_round(z=1.0, dim=3000, indicator_std=0.0, send_indicator=False, seed=0, dropped=()):
    k, t = FIXTURE
    server = Server(k, t, fixed_beacon=BEACON)
    clients = [Client(i, server.signing.public_bytes, corruption_fraction=0.0) for i in range(N)]
    cohort = honest_noise_cohort(12, N, 0.2)
    q = Quantizer(clip=1.0, n_clients=N, noise_multiplier=z, noise_cohort=cohort, indicator_std=indicator_std,
                  send_indicator=send_indicator)
    rng = np.random.default_rng(seed)
    grads = {i: rng.normal(0, 0.03, dim) for i in range(N)}
    res = SecureAggregationRound(server, clients, 1.0).run(1, np.zeros(dim, np.float32), lambda i: grads[i], q, 1.0,
                                                           drop_before_payload=set(dropped))
    want = sum(clip_l2(grads[i], 1.0)[0] for i in range(N) if i not in set(dropped))
    return res, want, q, grads


def test_skellam_sampler_mean_variance_and_closure():
    rng = noise_rng(seed=1)
    x = sample_skellam(rng, 50.0, 200_000)
    assert abs(x.mean()) < 0.1
    assert 48 < x.var() < 52
    y = sum(sample_skellam(rng, 5.0, 200_000) for _ in range(10))
    assert 48 < y.var() < 52
    assert x.dtype == np.int64


def test_accountant_is_sound_and_tight_against_the_exact_gaussian_curve():
    for z in (0.8, 1.0, 2.0, 5.0):
        for rounds in (1, 10, 50):
            ours = epsilon_from_rdp(rounds * rdp_gaussian(1.0, z), 1e-5)[0]
            exact = _exact_gaussian_epsilon(z / math.sqrt(rounds), 1e-5)
            assert exact <= ours <= 1.2 * exact, (z, rounds, ours, exact)


def test_skellam_rdp_is_at_least_gaussian_and_converges_to_it():
    for var in (10.0, 1e4, 1e8):
        assert np.all(rdp_skellam(math.sqrt(var), math.sqrt(var), var) >= rdp_gaussian(math.sqrt(var), math.sqrt(var)))
    assert np.allclose(rdp_skellam(1e6, 1e6, 1e12), rdp_gaussian(1e6, 1e6), rtol=1e-4)


def test_calibration_inverts_the_accountant():
    for target in (1.0, 4.0, 8.0):
        z = calibrate_noise(lambda z: distributed_epsilon(z, clip=1.0, n_clients=100, noise_cohort=30, dim=5000,
                                                          rounds=20), target)
        got = distributed_epsilon(z, clip=1.0, n_clients=100, noise_cohort=30, dim=5000, rounds=20)
        assert target * 0.99 < got <= target * (1 + 1e-6)


def test_accountant_composes_and_ignores_rounds_without_release():
    acc = PrivacyAccountant(1e-5)
    assert acc.epsilon == 0.0
    e1 = acc.spend(rdp_gaussian(1.0, 2.0))
    assert acc.spend(None) == e1 and acc.rounds == 1
    assert acc.spend(rdp_gaussian(1.0, 2.0)) > e1


def test_randomised_rounding_is_unbiased():
    q = Quantizer(clip=1.0, n_clients=10, seed=3)
    q.scale = 4.0
    v = np.full(20_000, 0.3)
    enc = q.decode(q.encode(v, conditional=False))
    assert abs(enc.mean() - 0.3) < 0.005
    assert set(np.unique(enc * 4.0)) <= {1.0, 2.0}


def test_conditional_rounding_meets_the_sensitivity_bound():
    q = Quantizer(clip=1.0, n_clients=24, noise_multiplier=1.0, noise_cohort=7, seed=1)
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = clip_l2(rng.normal(0, 1, 500), 1.0)[0]
        enc = q.encode(v).astype(np.int64)
        enc = np.where(enc >= (1 << 31), enc - (1 << 32), enc).astype(np.float64)
        assert float(enc @ enc) <= q.norm_bound(500) ** 2
    assert rounding_norm_bound(10.0, 1.0, 100) <= 10.0 + math.sqrt(100) / 2


def test_noise_headroom_prevents_wraparound():
    for n, z, cohort in ((100, 2.0, 30), (1000, 1.0, 300), (24, 5.0, 7)):
        s = noisy_scale(1 << 32, n, 1.0, z, cohort)
        worst = n * s + n + 8 * z * s * math.sqrt(n / cohort)
        assert worst < (1 << 31)
        assert s < noisy_scale(1 << 32, n, 1.0)


def test_noise_cohort_counts_only_guaranteed_honest_survivors():
    assert honest_noise_cohort(50, 100, 0.0) == 50
    assert honest_noise_cohort(50, 100, 0.2) == 30
    assert honest_noise_cohort(5, 100, 0.2) == 1


def test_distributed_noise_has_the_calibrated_std():
    res, want, q, _ = _dp_round(z=1.0)
    err = res.aggregate - want
    expected = q.aggregate_noise_std(res.n_included)
    assert res.ok
    assert abs(err.mean()) < 0.1 * expected
    assert 0.9 * expected < err.std() < 1.1 * expected


def test_dp_round_survives_dropout():
    res, want, q, _ = _dp_round(z=1.0, dropped=(2, 9))
    assert res.ok and res.n_included == N - 2
    err = res.aggregate - want
    assert 0.9 * q.aggregate_noise_std(N - 2) < err.std() < 1.1 * q.aggregate_noise_std(N - 2)


def test_noised_clip_indicator_is_decoded_as_a_signed_count():
    res, _, q, grads = _dp_round(z=1.0, indicator_std=3.0, send_indicator=True)
    true_count = sum(1 for g in grads.values() if np.linalg.norm(g) <= 1.0)
    assert res.ok and isinstance(res.indicator_sum, int)
    assert abs(res.indicator_sum - true_count) < 8 * 3.0 * math.sqrt(N / q.noise_cohort)
    assert signed_mod((1 << 32) - 3) == -3


def test_without_dp_the_round_is_exact_up_to_rounding():
    k, t = FIXTURE
    server = Server(k, t, fixed_beacon=BEACON)
    clients = [Client(i, server.signing.public_bytes, corruption_fraction=0.0) for i in range(N)]
    q = Quantizer(clip=1.0, n_clients=N)
    rng = np.random.default_rng(0)
    grads = {i: rng.normal(0, 0.03, 500) for i in range(N)}
    res = SecureAggregationRound(server, clients, 1.0).run(1, np.zeros(500, np.float32), lambda i: grads[i], q, 1.0)
    want = sum(clip_l2(grads[i], 1.0)[0] for i in range(N))
    assert np.abs(res.aggregate - want).max() <= N / q.scale
    assert q.round_rdp(500) is None


def test_client_refuses_to_send_an_unnoised_indicator_under_dp():
    with raises(ProtocolViolation):
        _dp_round(z=1.0, indicator_std=0.0, send_indicator=True)


def test_config_calibrates_to_a_target_epsilon():
    cfg = ProtocolConfig(n_clients=100, target_epsilon=4.0, clip_strategy="fixed", sparsity=0.25)
    z = cfg.resolved_noise_multiplier(18_378, rounds=20)
    got = distributed_epsilon(z, clip=1.0, n_clients=100, noise_cohort=cfg.resolved_noise_cohort(),
                              dim=int(round(18_378 * 0.25)), rounds=20)
    assert abs(got - 4.0) < 0.05
    with raises(ValueError):
        cfg.resolved_noise_multiplier(18_378)
    assert ProtocolConfig(n_clients=100).resolved_noise_multiplier(18_378) == 0.0
