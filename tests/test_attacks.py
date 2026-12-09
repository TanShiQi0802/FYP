import hashlib
import numpy as np
from _harness import raises
from vanguard_fl.crypto import keys as ck
from vanguard_fl.protocol.beacon import CommitRevealBeacon, ExternalBeacon, randk_seed
from vanguard_fl.protocol.client import Client, ProtocolViolation
from vanguard_fl.protocol.quantize import Quantizer, clip_l2
from vanguard_fl.protocol.server import Server

DIM = 120
CLIP = 1.0

def _public_randomness(round_no: int) -> bytes:
    return hashlib.sha256(b"public-randomness|" + int(round_no).to_bytes(8, "big"))

def test_server_cannot_isolate_a_client_by_declaring_everyone_else_dropped():
    n, victim = 24, 7
    server = Server(11, 11, fixed_beacon=b"\x11" * 32)
    clients = [Client(i, server.signing.public_bytes) for i in range(n)]
    rng = np.random.default_rng(0)
    grads = {i: rng.normal(0, 0.03, DIM) for i in range(n)}
    q = Quantizer(clip=CLIP, n_clients=n)
    weights = rng.normal(0, 1, DIM).astype(np.float32)

    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    outbox = []

    for c in clients:
        outbox.extend(c.on_setup(setup))
    for cid, msgs in server.route_shares(outbox).items():
        clients[cid].on_shares(msgs, setup)

    broadcast = server.broadcast_model(weights, CLIP)
    payloads = [c.compute_payload(broadcast, grads[c.id], q, 1.0) for c in clients]

    server.collect(payloads)
    assert len(server.accepted) == n, "every payload should be accepyted before the attack"
    server.accepted = {victim: server.accepted[victim]}
    ann = server.announce_roster()
    assert ann.survivors == [victim] and len(ann.dropped) == n - 1

    refused = 0
    for c in clients:
        try: 
            c.on_roster(ann)
        except ProtocolViolation:
            refused += 1
    assert refused > 0, ("no client refused a cohort of size 1 -- the server can isolate a victim")

def test_client_refuses_sub_threshold_parameter():
    n = 24
    server = Server(11, 2, fixed_beacon=b"\x11" * 32)
    clients = [Client(i, server.signing.public_bytes) for i in range(n)]
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    assert setup.threshold == 2, "the server really did annnounce t = 2"
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)

def test_beacon_cannot_be_chosen_by_server():
    n = 24
    source = ExternalBeacon(_public_randomness)
    server = Server(11, 11, fixed_beacon=b"\x99" * 32)
    clients = [Client(i, server.signing.public_bytes, beacon_source=source) for i in range(n)]
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)

def test_commit_reveal_beacon_rejects_a_forged_contribution():
    n = 24
    source = CommitRevealBeacon()
    server = Server(11, 11, beacon_source=source)
    clients = [Client(i, server.signing.public_bytes, beacon_source=source) for i in range(n)]
    adverts = [c.advertise(1) for c in clients]
    reveals = {c.id: c.reveal_beacon_contribution() for c in clients}
    clients[0].on_setup(server.open_round(adverts, 1, reveals=reveals))

    for c in clients:
        c.advertise(1)
    reveals = {c.id: c.reveal_beacon_contribution() for c in clients}
    reveals[3] = b"\x00" * 64
    setup = server.open_round(adverts, 1, reveals=reveals)
    with raises(ProtocolViolation):
        clients[0].on_setup(setup)

def test_sparsity_seed_is_derived_from_the_beacon():
    n = 24
    source = ExternalBeacon(_public_randomness)
    server = Server(11, 11, beacon_source=source)
    clients = [Client(i, server.signing.public_bytes, beacon_source=source) for i in range(n)]
    adverts = [c.advertise(1) for c in clients]
    setup = server.open_round(adverts, 1)

    for c in clients:
        c.on_setup(setup)

    rng = np.random.default_rng(0)
    weights = rng.normal(0, 1, DIM).astype(np.float32)
    broadcast = server.broadcast_model(weights, CLIP)

    assert setup.beacon == source.for_round(1)
    assert broadcast.sparsity_seed == randk_seed(setup.beacon, 1)
