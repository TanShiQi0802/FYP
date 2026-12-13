import copy

import numpy as np

from _harness import raises
from vanguard_fl.crypto import keys as ck
from vanguard_fl.protocol.beacon import randk_seed
from vanguard_fl.protocol.client import Client, ProtocolViolation, roster_message
from vanguard_fl.protocol.messages import RosterAnnouncement
from vanguard_fl.protocol.quantize import Quantizer, clip_l2
from vanguard_fl.protocol.round import SecureAggregationRound
from vanguard_fl.protocol.server import Server, model_hash
from vanguard_fl.protocol.sparsify import plan
from vanguard_fl.protocol.topology import Topology

DIM = 120
CLIP = 1.0
BEACON = b"\x11" * 32

FIXTURES = {12: (10, 5), 16: (12, 5), 20: (6, 5), 24: (20, 6)}


def build(n=24, dropout=0.0, sparsity=1.0, seed=0, degree=None, threshold=None):
    k, t = FIXTURES[n] if degree is None else (degree, threshold)
    server = Server(k, t, fixed_beacon=BEACON)
    clients = [Client(i, server.signing.public_bytes, corruption_fraction=0.0)
               for i in range(n)]
    rng = np.random.default_rng(seed)
    grads = {i: rng.normal(0, 0.03, DIM) for i in range(n)}
    q = Quantizer(clip=CLIP, n_clients=n)
    driver = SecureAggregationRound(server, clients, sparsity)
    weights = rng.normal(0, 1, DIM).astype(np.float32)
    return server, clients, grads, q, driver, weights


def expected_sum(grads, included, sparsity, round_no, beacon=BEACON):
    idx, _ = plan(DIM, sparsity, randk_seed(beacon, round_no), round_no)
    return sum(clip_l2(grads[i], CLIP)[0][idx] for i in sorted(included))


def test_aggregate_matches_plaintext_sum_with_no_dropout():
    server, clients, grads, q, driver, w = build()
    res = driver.run(1, w, lambda i: grads[i], q, CLIP)
    assert res.ok, res.reason
    assert res.n_included == len(clients)
    want = expected_sum(grads, range(len(clients)), 1.0, 1)
    assert np.abs(res.aggregate - want).max() < 1e-5


def test_aggregate_survives_early_dropout():
    n = 24
    server, clients, grads, q, driver, w = build(n=n, dropout=0.3)
    dropped = {0, 1, 2, 3, 4, 5, 6}
    res = driver.run(1, w, lambda i: grads[i], q, CLIP,
                     drop_before_payload=dropped)
    assert res.ok, res.reason
    assert res.n_included == n - len(dropped)
    want = expected_sum(grads, set(range(n)) - dropped, 1.0, 1)
    assert np.abs(res.aggregate - want).max() < 1e-5


def test_aggregate_survives_late_dropout():
    n = 24
    server, clients, grads, q, driver, w = build(n=n, dropout=0.3)
    late = {0, 1, 2, 3}
    res = driver.run(1, w, lambda i: grads[i], q, CLIP,
                     drop_before_release=late)
    assert res.ok, res.reason
    assert res.n_included == n
    want = expected_sum(grads, range(n), 1.0, 1)
    assert np.abs(res.aggregate - want).max() < 1e-5


def test_sparsified_aggregate_is_correct_and_smaller():
    n = 24
    server, clients, grads, q, driver, w = build(n=n, sparsity=0.25)
    res = driver.run(1, w, lambda i: grads[i], q, CLIP)
    assert res.ok, res.reason
    want = expected_sum(grads, range(n), 0.25, 1)
    assert res.aggregate.size == 30
    assert np.abs(res.aggregate - want).max() < 1e-5


def test_round_aborts_rather_than_leaking_a_partial_sum():
    n = 20
    server = Server(6, 5, fixed_beacon=b"\x22" * 32)
    clients = [Client(i, server.signing.public_bytes, corruption_fraction=0.0)
               for i in range(n)]
    rng = np.random.default_rng(1)
    grads = {i: rng.normal(0, 0.03, DIM) for i in range(n)}
    q = Quantizer(clip=CLIP, n_clients=n)
    driver = SecureAggregationRound(server, clients, 1.0)
    res = driver.run(1, rng.normal(0, 1, DIM).astype(np.float32),
                     lambda i: grads[i], q, CLIP,
                     drop_before_release=set(range(16)))
    assert not res.ok
    assert res.aggregate is None
    assert "unrecoverable" in res.reason


def test_masked_payload_hides_the_gradient():
    server, clients, grads, q, driver, w = build(n=16)
    captured = {}

    def tamper(stage, obj):
        if stage == "payloads":
            captured["p"] = list(obj)
        return obj

    res = driver.run(1, w, lambda i: grads[i], q, CLIP, tamper=tamper)
    assert res.ok
    masked, clear = [], []
    for p in captured["p"]:
        masked.append(p.vector[:-1].astype(np.float64))
        clear.append(q.encode(clip_l2(grads[p.client_id], CLIP)[0]).astype(np.float64))
        assert not np.array_equal(p.vector[:-1], clear[-1])
    masked, clear = np.concatenate(masked), np.concatenate(clear)
    assert abs(np.corrcoef(masked, clear)[0, 1]) < 0.07
    assert 0.4 * 2**32 < masked.mean() < 0.6 * 2**32


def test_server_cannot_read_the_shares_it_routes():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    msgs = clients[0].on_setup(setup)
    m = msgs[0]
    eve = ck.gen_comm_keypair()
    with raises(Exception):
        ck.decrypt_from(eve.private, setup.adverts[m.sender].comm_public, m.ciphertext,
                        Client._share_aad(1, m.sender, m.receiver))


def _graph(setup):
    return Topology(setup.roster, setup.beacon, setup.degree)


def test_forged_key_advert_is_caught():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    target = _graph(setup).neighbors(0)[0]
    evil = ck.gen_mask_keypair()
    forged = copy.copy(setup.adverts[target])
    forged.mask_public = evil.public_bytes
    setup.adverts[target] = forged
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)


def test_advert_cannot_be_filed_under_a_different_client_id():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    first, second = _graph(setup).neighbors(0)[:2]
    setup.adverts[first] = setup.adverts[second]
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)


def test_missing_neighbour_advert_is_caught():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    view = server.deliver_setup(setup)[0]
    del view.adverts[_graph(setup).neighbors(0)[0]]
    with raises(ProtocolViolation):
        clients[0].on_setup(view)


def test_each_client_receives_and_checks_only_its_neighbours_adverts():
    server, clients, grads, q, driver, w = build(n=24)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    graph = _graph(setup)
    views = server.deliver_setup(setup)
    for c in clients:
        assert sorted(views[c.id].adverts) == graph.neighbors(c.id)
        assert views[c.id].nbytes() < setup.nbytes()
    stranger = next(v for v in setup.roster if v != 0 and v not in graph.neighbors(0))
    forged = copy.copy(setup.adverts[stranger])
    forged.mask_public = ck.gen_mask_keypair().public_bytes
    setup.adverts[stranger] = forged
    assert len(clients[0].on_setup(setup)) == setup.degree


def test_round_reports_per_client_and_server_time():
    server, clients, grads, q, driver, w = build(n=24)
    res = driver.run(1, w, lambda i: grads[i], q, CLIP)
    assert res.ok
    st = res.stats
    assert 0 < st["client_seconds_mean"] <= st["client_seconds_max"] <= st["client_seconds_total"]
    assert abs(st["client_seconds_total"] - 24 * st["client_seconds_mean"]) < 1e-9
    assert st["server_seconds"] > 0


def test_tampered_setup_broadcast_is_rejected():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    setup.beacon = bytes((setup.beacon[0] ^ 1,)) + setup.beacon[1:]
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)


def test_unsigned_setup_broadcast_is_rejected():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    impostor = ck.gen_signing_keypair()
    setup.signature = ck.sign(impostor, b"not the real setup digest")
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)


def test_equivocating_server_is_caught():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    for c in clients:
        c.on_setup(setup)

    def signed(survivors, dropped):
        return RosterAnnouncement(
            1, survivors, dropped,
            ck.sign(server.signing, roster_message(1, survivors, dropped)))

    all_ids = list(range(12))
    clients[0].on_roster(signed(all_ids, []))
    with raises(ProtocolViolation):
        clients[0].on_roster(signed([i for i in all_ids if i != 3], [3]))


def test_unsigned_roster_is_rejected():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    clients[0].on_setup(setup)
    impostor = ck.gen_signing_keypair()
    ann = RosterAnnouncement(1, list(range(12)), [],
                             ck.sign(impostor, roster_message(1, list(range(12)), [])))
    with raises(ProtocolViolation):
        clients[0].on_roster(ann)


def test_payload_for_a_different_model_is_discarded():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    outbox = []
    for c in clients:
        outbox.extend(c.on_setup(setup))
    for cid, ms in server.route_shares(outbox).items():
        clients[cid].on_shares(ms, setup)

    good = server.broadcast_model(w, CLIP)
    rogue = copy.copy(good)
    rogue.weights = w + 1.0
    rogue.model_hash = model_hash(rogue.weights, 1)

    payloads = [c.compute_payload(good if c.id != 7 else rogue, grads[c.id], q, 1.0)
                for c in clients]
    server.collect(payloads)
    assert 7 in server.rejected and server.rejected[7] == "model hash mismatch"
    assert set(server.accepted) == set(range(12)) - {7}


def test_tampered_payload_signature_is_rejected():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    outbox = []
    for c in clients:
        outbox.extend(c.on_setup(setup))
    for cid, ms in server.route_shares(outbox).items():
        clients[cid].on_shares(ms, setup)
    bc = server.broadcast_model(w, CLIP)
    payloads = [c.compute_payload(bc, grads[c.id], q, 1.0) for c in clients]
    payloads[2].vector = payloads[2].vector + np.uint32(1)
    server.collect(payloads)
    assert server.rejected.get(2) == "bad signature"


def test_client_refuses_to_release_both_share_types_for_one_target():
    server, clients, grads, q, driver, w = build(n=12)
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    outbox = []
    for c in clients:
        outbox.extend(c.on_setup(setup))
    for cid, ms in server.route_shares(outbox).items():
        clients[cid].on_shares(ms, setup)

    victim = clients[0].neighbors[0]
    ids = list(range(12))

    def signed(survivors, dropped):
        return RosterAnnouncement(
            1, survivors, dropped,
            ck.sign(server.signing, roster_message(1, survivors, dropped)))

    rel = clients[0].on_roster(signed(ids, []))
    assert victim in rel.self_seed_shares and victim not in rel.mask_key_shares
    clients[0]._answered_roster = None
    with raises(ProtocolViolation):
        clients[0].on_roster(signed([i for i in ids if i != victim], [victim]))


def test_two_rounds_use_independent_masks():
    server, clients, grads, q, driver, w = build(n=12)
    captured = []

    def tamper(stage, obj):
        if stage == "payloads":
            captured.append(list(obj))
        return obj

    for r in (1, 2):
        driver.run(r, w, lambda i: grads[i], q, CLIP,
                   tamper=tamper)
    assert not np.array_equal(captured[0][0].vector, captured[1][0].vector)
