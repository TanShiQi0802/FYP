from _harness import raises
from vanguard_fl.config import (
    binom_at_least,
    binom_below,
    degree_floor,
    feasibility_map,
    privacy_threshold_floor,
    recommend_parameters,
)

GAMMA = 0.2
EPS = 1e-6


def test_recommended_parameters_satisfy_both_tail_bounds():
    for n, delta in ((100, 0.1), (500, 0.3), (1000, 0.1)):
        k, t = recommend_parameters(n, delta, corruption_fraction=GAMMA, failure_prob=EPS)
        assert binom_below(k, t, 1 - delta) <= EPS / n, (n, delta, k, t)
        assert binom_at_least(k, t, GAMMA) <= EPS / n, (n, delta, k, t)


def test_tail_bound_is_stricter_than_the_mean_rule():
    assert binom_at_least(14, 4, GAMMA) > 0.25
    k, t = recommend_parameters(100, 0.1, corruption_fraction=GAMMA, failure_prob=EPS)
    assert (k, t) == (46, 27)
    assert binom_at_least(k, t, GAMMA) <= EPS / 100


def test_known_infeasible_configurations_raise():
    for n, delta in ((24, 0.1), (24, 0.3), (100, 0.3)):
        with raises(ValueError):
            recommend_parameters(n, delta, corruption_fraction=GAMMA, failure_prob=EPS)


def test_feasibility_map_matches_the_published_region():
    got = feasibility_map([24, 50, 100, 500, 1000], [0.0, 0.1, 0.3],
                          corruption_fraction=GAMMA, failure_prob=EPS)
    assert got[(24, 0.0)] == (11, 11)
    assert got[(24, 0.1)] is None
    assert got[(24, 0.3)] is None
    assert got[(50, 0.1)] == (44, 26)
    assert got[(50, 0.3)] is None
    assert got[(100, 0.1)] == (46, 27)
    assert got[(100, 0.3)] is None
    assert got[(500, 0.3)] == (120, 53)
    assert got[(1000, 0.1)] == (53, 31)
    assert got[(1000, 0.3)] == (124, 55)


def test_zero_dropout_optimum_is_unanimity_and_is_degenerate():
    for n in (24, 100, 1000):
        k, t = recommend_parameters(n, 0.0, corruption_fraction=GAMMA, failure_prob=EPS)
        assert k == t
        assert k == degree_floor(n, GAMMA, EPS)


def test_client_side_floors_agree_with_the_search():
    for n, delta in ((100, 0.1), (500, 0.3), (1000, 0.1)):
        k, t = recommend_parameters(n, delta, corruption_fraction=GAMMA, failure_prob=EPS)
        assert k >= degree_floor(n, GAMMA, EPS)
        assert t >= privacy_threshold_floor(k, n, GAMMA, EPS)


def test_no_corruption_disables_the_privacy_floor():
    assert degree_floor(50, 0.0, EPS) == 1
    assert privacy_threshold_floor(10, 50, 0.0, EPS) == 1
