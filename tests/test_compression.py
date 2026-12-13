import numpy as np

from _harness import raises
from vanguard_fl.protocol.client import Client
from vanguard_fl.protocol.quantize import AdaptiveClipper, Quantizer, clip_l2
from vanguard_fl.protocol.server import Server
from vanguard_fl.protocol.sparsify import densify, plan, rand_k_indices, sparsify


def test_sum_roundtrips_within_quantisation_error():
    n, d = 64, 500
    q = Quantizer(clip=1.0, n_clients=n)
    rng = np.random.default_rng(0)
    vecs = [clip_l2(rng.normal(0, 0.05, d), 1.0)[0] for _ in range(n)]
    agg = np.zeros(d, dtype=np.uint32)
    for v in vecs:
        agg = agg + q.encode(v)
    assert np.abs(q.decode(agg) - np.sum(vecs, axis=0)).max() < 1e-5


def test_negative_values_survive():
    q = Quantizer(clip=1.0, n_clients=4)
    v = np.array([-0.5, 0.25, 0.0])
    assert np.allclose(q.decode(q.encode(v)), v, atol=1e-6)


def test_unclipped_input_is_rejected_not_silently_wrapped():
    q = Quantizer(clip=1.0, n_clients=4)
    with raises(ValueError):
        q.encode(np.array([1e9]))


def test_clip_scales_to_the_bound():
    v = np.array([3.0, 4.0])
    out, norm, within = clip_l2(v, 1.0)
    assert not within and abs(norm - 5.0) < 1e-9
    assert abs(np.linalg.norm(out) - 1.0) < 1e-9
    same, _, within = clip_l2(np.array([0.1, 0.1]), 1.0)
    assert within


def test_quantile_clipper_moves_toward_target():
    c = AdaptiveClipper(1.0, "quantile", target_quantile=0.5, lr=0.5)
    for _ in range(20):
        c.update(1.0)
    tightened = c.clip
    assert tightened < 1.0
    for _ in range(40):
        c.update(0.0)
    assert c.clip > tightened


def test_decay_clipper_is_monotone():
    c = AdaptiveClipper(1.0, "decay", decay=0.9)
    vals = [c.update() for _ in range(5)]
    assert vals == sorted(vals, reverse=True)


def test_randk_is_deterministic_and_uniform():
    a, k = plan(1000, 0.1, b"seed", 3)
    b, _ = plan(1000, 0.1, b"seed", 3)
    c, _ = plan(1000, 0.1, b"seed", 4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(np.unique(a)) == k == 100
    counts = np.zeros(50)
    for r in range(400):
        idx, _ = plan(50, 0.2, b"s", r)
        counts[idx] += 1
    assert counts.min() > counts.mean() * 0.6


def test_sparsify_densify_roundtrip():
    v = np.arange(20, dtype=np.float64)
    idx = rand_k_indices(b"q" * 32, 20, 5)
    dense = densify(sparsify(v, idx), idx, 20)
    assert np.array_equal(dense[idx], v[idx])
    assert dense.sum() == v[idx].sum()


def test_within_bound_fraction_is_invariant_to_sparsity():
    n, dim, clip = 24, 120, 1.0
    server = Server(20, 6, fixed_beacon=b"\x55" * 32)
    clients = [Client(i, server.signing.public_bytes, corruption_fraction=0.0)
               for i in range(n)]
    q = Quantizer(clip=clip, n_clients=n)

    rng = np.random.default_rng(3)
    unit = rng.normal(0, 1, (n, dim))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    grads = {i: unit[i] * f for i, f in enumerate(rng.uniform(0.3, 2.5, n))}
    weights = rng.normal(0, 1, dim).astype(np.float32)

    def run_round(round_no, sparsity):
        adverts = [c.advertise(round_no) for c in clients]
        setup = server.open_round(adverts, round_no)
        outbox = []
        for c in clients:
            outbox.extend(c.on_setup(setup))
        for cid, msgs in server.route_shares(outbox).items():
            clients[cid].on_shares(msgs, setup)
        broadcast = server.broadcast_model(weights, clip)
        payloads = [c.compute_payload(broadcast, grads[c.id], q, sparsity) for c in clients]
        server.collect(payloads)
        releases = [c.on_roster(server.announce_roster()) for c in clients]
        return server.aggregate(releases, q)

    fractions = {}
    for round_no, sparsity in enumerate((1.0, 0.25, 0.1), start=1):
        res = run_round(round_no, sparsity)
        assert res.ok, res.reason
        fractions[sparsity] = res.fraction_within_clip

    spread = max(fractions.values()) - min(fractions.values())
    assert spread < 0.03, fractions
