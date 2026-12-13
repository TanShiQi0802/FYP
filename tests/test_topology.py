from _harness import raises
from vanguard_fl.protocol.topology import Topology, deterministic_permutation, recommended_degree


def _t(n, k=None, beacon=b"beacon"):
    return Topology(list(range(n)), beacon, k or recommended_degree(n))


def test_is_k_regular_and_symmetric():
    for n in (10, 11, 64, 101, 250):
        t = _t(n)
        assert t.is_regular()
        for c in t.roster:
            for nb in t.neighbors(c):
                assert c in t.neighbors(nb)
                assert nb != c


def test_same_inputs_give_same_graph():
    assert _t(50).edges() == _t(50).edges()


def test_beacon_changes_the_graph():
    assert _t(50, beacon=b"A").edges() != _t(50, beacon=b"B").edges()


def test_roster_changes_the_graph():
    a = Topology(list(range(50)), b"x", 8).edges()
    b = Topology(list(range(51)), b"x", 8).edges()
    assert a != b


def test_client_cannot_pick_its_own_position():
    before = Topology(list(range(40)), b"z", 8)
    after = Topology(list(range(41)), b"z", 8)
    moved = sum(1 for c in range(40) if before.position(c) != after.position(c))
    assert moved > 30


def test_degree_is_logarithmic():
    assert recommended_degree(100) < recommended_degree(1000) < 60
    assert recommended_degree(1000) < 2 * recommended_degree(100)
    assert recommended_degree(10_000) < recommended_degree(1000) + 12


def test_permutation_is_a_permutation():
    items = list(range(200))
    perm = deterministic_permutation(items, b"seed" * 8)
    assert sorted(perm) == items
    assert perm != items
