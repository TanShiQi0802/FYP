from __future__ import annotations
import hashlib
import secrets
from typing import Dict, List, Optional, Sequence
import numpy as np
from ..config import default_min_cohort, degree_floor, privacy_threshold_floor
from ..crypto import keys as ck
from ..crypto.field import field_to_bytes
from ..crypto.prg import prg_vector
from ..crypto.shamir import share
from ..privacy import noise_rng, sample_skellam
from .beacon import randk_seed
from .messages import (
    KeyAdvert,
    MaskedPayload,
    ModelBroadcast,
    RosterAnnouncement,
    SetupBroadcast,
    ShareMessage,
    ShareRelease,
)
from .quantize import Quantizer, clip_l2
from .sparsify import plan
from .topology import Topology

class ProtocolViolation(Exception):
    pass

def _advert_message(round_no: int, client_id: int, mask_pub: bytes, comm_pub: bytes, commitment: bytes = b"") -> bytes:
    return (b"vanguard-advert|" + round_no.to_bytes(8, "big") + int(client_id).to_bytes(4, "big") + mask_pub + comm_pub + commitment)

def setup_message(round_no: int, roster: Sequence[int], beacon: bytes, degree: int, threshold: int, min_cohort: int = 0, min_survival_fraction: float = 0.0) -> bytes:
    h = hashlib.sha256()
    h.update(b"vanguard-setup|")
    h.update(int(round_no).to_bytes(8, "big"))
    h.update(beacon)
    h.update(int(degree).to_bytes(4, "big"))
    h.update(int(threshold).to_bytes(4, "big"))
    h.update(int(min_cohort).to_bytes(4, "big"))
    h.update(repr(float(min_survival_fraction)).encode())

    for cid in sorted(roster):
        h.update(int(cid).to_bytes(4, "big"))
    return h.digest()

def _payload_message(round_no: int, model_hash: bytes, vector: np.ndarray) -> bytes:
    return (b"vanguard-payload|" + round_no.to_bytes(8, "big") + model_hash + hashlib.sha256(vector.tobytes()).digest())

def roster_message(round_no: int, survivors: Sequence[int], dropped: Sequence[int]) -> bytes:
    h = hashlib.sha256()
    h.update(b"vanguard-roster|")
    h.update(int(round_no).to_bytes(8, "big"))
    for cid in sorted(survivors):
        h.update(b"S" + int(cid).to_bytes(4, "big"))
    for cid in sorted(dropped):
        h.update(b"D" + int(cid).to_bytes(4, "big"))
    return h.digest()

def pair_label(round_no: int) -> bytes:
    return b"vanguard-pairmask|" + int(round_no).to_bytes(8, "big")

def self_label(round_no: int) -> bytes:
    return b"vanguard-selfmask|" + int(round_no).to_bytes(8, "big")

def pair_sign(me: int, other: int) -> int:
    return 1 if me < other else -1

class Client:
    def __init__(self, client_id: int, server_signing_public: bytes, beacon_source=None, corruption_fraction: float = 0.2, failure_prob: float = 1e-6, min_cohort: Optional[int] = None, min_survival_fraction: Optional[float] = None, noise_seed: Optional[int] = None) -> None:
        self.id = client_id
        self.server_signing_public = server_signing_public
        self.beacon_source = beacon_source
        self.corruption_fraction = corruption_fraction
        self.failure_prob = failure_prob
        self.agreed_min_cohort = min_cohort
        self.agreed_min_survival_fraction = 0.5 if min_survival_fraction is None else min_survival_fraction
        self._noise = noise_rng(noise_seed)
        self.comm = ck.gen_comm_keypair()
        self.signing = ck.gen_signing_keypair()
        self.round_no: int = -1
        self.mask: Optional[ck.KeyPair] = None
        self.self_seed: bytes = b""
        self.topology: Optional[Topology] = None
        self.neighbors: List[int] = []
        self.threshold: int = 0
        self.beacon: bytes = b""
        self.min_cohort: int = 0
        self.min_survival_fraction: float = 0.0
        self.pair_seeds: Dict[int, bytes] = {}
        self.held_self_shares: Dict[int, int] = {}
        self.held_key_shares: Dict[int, int] = {}
        self.payload_dim: int = 0
        self._beacon_rho: bytes = b""
        self._beacon_nonce: bytes = b""
        self._answered_roster: Optional[bytes] = None
        self._released_targets: Dict[int, str] = {}

    def advertise(self, round_no: int) -> KeyAdvert:
        self.round_no = round_no
        self.mask = ck.gen_mask_keypair()
        self.self_seed = ck.random_field_seed()
        self.pair_seeds.clear()
        self.held_self_shares.clear()
        self.held_key_shares.clear()
        self._answered_roster = None
        self._released_targets.clear()
        commitment = b""
        if getattr(self.beacon_source, "needs_reveals", False):
            self._beacon_rho = secrets.token_bytes(32)
            self._beacon_nonce = secrets.token_bytes(32)
            commitment = self.beacon_source.commit(self._beacon_rho, self._beacon_nonce)
        sig = ck.sign(self.signing, _advert_message(round_no, self.id, self.mask.public_bytes, self.comm.public_bytes, commitment))

        return KeyAdvert(self.id, self.mask.public_bytes, self.comm.public_bytes, self.signing.public_bytes, sig, commitment)

    def reveal_beacon_contribution(self) -> bytes:
        if not self._beacon_rho:
            raise ProtocolViolation("no beacon contribution was committed this round")
        return self._beacon_rho + self._beacon_nonce

    def on_setup(self, setup: SetupBroadcast) -> List[ShareMessage]:
        if setup.round_no != self.round_no:
            raise ProtocolViolation("setup is for a different round")
        if self.id not in setup.roster:
            raise ProtocolViolation("client absent from canonical roster")

        digest = setup_message(setup.round_no, setup.roster, setup.beacon, setup.degree, setup.threshold, setup.min_cohort, setup.min_survival_fraction)

        if not ck.verify(self.server_signing_public, setup.signature, digest):
            raise ProtocolViolation("setup broadcast signature invalid")

        full_check = bool(getattr(self.beacon_source, "needs_reveals", False))
        if full_check:
            for cid in setup.roster:
                self._check_advert(setup, cid)

        if self.beacon_source is not None:
            commitments = {cid: a.beacon_commitment for cid, a in setup.adverts.items()}
            if not self.beacon_source.verify(setup.round_no, setup.beacon, setup.reveals, commitments):
                raise ProtocolViolation(
                    f"beacon does not match the {self.beacon_source.name} source: "
                    f"the server may have chosen it")

        n = len(setup.roster)
        k_floor = degree_floor(n, self.corruption_fraction, self.failure_prob)
        if setup.degree < k_floor:
            raise ProtocolViolation(
                f"degree {setup.degree} below the local floor {k_floor} for {n} clients at {self.corruption_fraction:.0%} corruption"

            )
        t_floor = privacy_threshold_floor(setup.degree, n, self.corruption_fraction, self.failure_prob)
        if setup.threshold < t_floor:
             raise ProtocolViolation(
                f"threshold {setup.threshold} below the local floor {t_floor} for degree {setup.degree}: a corrupt coalition would reach it"
            )
        l_floor = default_min_cohort(n) if self.agreed_min_cohort is None else self.agreed_min_cohort
        if setup.min_cohort < l_floor:
            raise ProtocolViolation(
                f"minimum cohort {setup.min_cohort} below the agreed {l_floor}: the server may be preparing to isolate a client"
            )
        if setup.min_survival_fraction < self.agreed_min_survival_fraction:
            raise ProtocolViolation(
                f"minimum surviving fraction {setup.min_survival_fraction:.0%} below the agreed {self.agreed_min_survival_fraction:.0%}"
            )

        self.threshold = setup.threshold
        self.beacon = setup.beacon
        self.min_cohort = setup.min_cohort
        self.min_survival_fraction = setup.min_survival_fraction
        self.topology = Topology(setup.roster, setup.beacon, setup.degree)
        self.neighbors = self.topology.neighbors(self.id)
        if len(self.neighbors) < self.threshold:
            raise ProtocolViolation(f"degree {len(self.neighbors)} below threshold {self.threshold}")
        if not full_check:
            for v in self.neighbors:
                self._check_advert(setup, v)
        label = pair_label(setup.round_no)
        for v in self.neighbors:
            self.pair_seeds[v] = ck.dh_agree(self.mask.private, setup.adverts[v].mask_public, label)
        seed_shares = share(int.from_bytes(self.self_seed, "big"), self.threshold, self.neighbors)
        key_shares = share(self.mask.private_int, self.threshold, self.neighbors)

        out: List[ShareMessage] = []
        for v in self.neighbors:
            blob = field_to_bytes(seed_shares[v]) + field_to_bytes(key_shares[v])
            aad = self._share_aad(setup.round_no, self.id, v)
            ct = ck.encrypt_for(self.comm.private, setup.adverts[v].comm_public, blob, aad)
            out.append(ShareMessage(self.id, v, setup.round_no, ct))
        return out

    @staticmethod
    def _check_advert(setup: SetupBroadcast, cid: int) -> None:
        advert = setup.adverts.get(cid)
        if advert is None:
            raise ProtocolViolation(f"setup is missing the key advert of client {cid}")
        if advert.client_id != cid:
            raise ProtocolViolation(f"advert filed under slot {cid} claims to be client {advert.client_id}")
        msg = _advert_message(setup.round_no, cid, advert.mask_public, advert.comm_public, advert.beacon_commitment)
        if not ck.verify(advert.signing_public, advert.signature, msg):
            raise ProtocolViolation(f"unsigned or forged key advert for client {cid}")

    @staticmethod
    def _share_aad(round_no: int, sender: int, receiver: int) -> bytes:
        return (b"vanguard-share|" + int(round_no).to_bytes(8, "big") + int(sender).to_bytes(4, "big") + int(receiver).to_bytes(4, "big"))

    def on_shares(self, messages: Sequence[ShareMessage], setup: SetupBroadcast) -> None:
        for m in messages:
            if m.receiver != self.id or m.round_no != self.round_no:
                raise ProtocolViolation("share misrouted by server")
            if m.sender not in self.neighbors:
                raise ProtocolViolation(f"share from non-neighbour {m.sender}")
            aad = self._share_aad(m.round_no, m.sender, self.id)
            blob = ck.decrypt_from(self.comm.private, setup.adverts[m.sender].comm_public, m.ciphertext, aad)
            self.held_self_shares[m.sender] = int.from_bytes(blob[:32], "big")
            self.held_key_shares[m.sender] = int.from_bytes(blob[32:], "big")

    def compute_payload(self, broadcast: ModelBroadcast, gradient: np.ndarray, quantizer: Quantizer, sparsity: float) -> MaskedPayload:
        if broadcast.round_no != self.round_no:
            raise ProtocolViolation("model broadcast is for a different round")

        clipped_full, _, within = clip_l2(np.asarray(gradient, dtype=np.float64), broadcast.clip)
        seed = randk_seed(self.beacon, broadcast.round_no)
        indices, _ = plan(clipped_full.size, sparsity, seed, broadcast.round_no)
        clipped = clipped_full[indices]

        body = quantizer.encode(clipped).astype(np.int64)
        bit = (1 if within else 0) if quantizer.send_indicator else 0
        if quantizer.private:
            body = body + sample_skellam(self._noise, quantizer.client_noise_variance(), body.size)
            if quantizer.send_indicator:
                if quantizer.indicator_std <= 0:
                    raise ProtocolViolation("the clip indicator must be noised when differential privacy is on")
                bit += int(sample_skellam(self._noise, quantizer.indicator_client_variance(), 1)[0])
        vector = np.mod(np.concatenate([body, np.array([bit], dtype=np.int64)]), quantizer.modulus).astype(np.uint32)
        self.payload_dim = vector.size
        vector = vector + self._masks(vector.size)

        sig = ck.sign(self.signing, _payload_message(self.round_no, broadcast.model_hash, vector))
        return MaskedPayload(self.id, self.round_no, broadcast.model_hash, vector, sig)

    def _masks(self, dim: int) -> np.ndarray:
        acc = prg_vector(self.self_seed, dim, label=self_label(self.round_no))
        for v, seed in self.pair_seeds.items():
            m = prg_vector(seed, dim)
            if pair_sign(self.id, v) > 0:
                acc = acc + m
            else:
                acc = acc - m
        return acc

    def on_roster(self, ann: RosterAnnouncement) -> ShareRelease:
        if ann.round_no != self.round_no:
            raise ProtocolViolation("roster is for a different round")

        digest = roster_message(ann.round_no, ann.survivors, ann.dropped)
        if not ck.verify(self.server_signing_public, ann.signature, digest):
            raise ProtocolViolation("server roster signature invalid")

        if self._answered_roster is not None and self._answered_roster != digest:
            raise ProtocolViolation("server equivocated: two different rosters this round")
        self._answered_roster = digest

        survivors, dropped = set(ann.survivors), set(ann.dropped)

        if survivors & dropped:
            raise ProtocolViolation("roster lists a client as both survivor and dropped")

        known = set(self.topology.roster)
        if not (survivors | dropped) <= known:
            raise ProtocolViolation("roster contains clients outside canonical roster")

        if len(survivors) < self.min_cohort:
            raise ProtocolViolation(
                f"cohort of {len(survivors)} is below the minimum {self.min_cohort}: "
                f"refusing to release shares"
            )

        floor = self.min_survival_fraction * len(known)
        if len(survivors) < floor:
            raise ProtocolViolation(
                f"cohort of {len(survivors)} is below {self.min_survival_fraction:.0%} "
                f"of the {len(known)}-client roster: refusing to release shares"
            )

        self_out: Dict[int, int] = {}
        key_out: Dict[int, int] = {}

        for sender, sh in self.held_self_shares.items():
            if sender in survivors:
                self._assert_single_release(sender, "self")
                self_out[sender] = sh

        for sender, sh in self.held_key_shares.items():
            if sender in dropped:
                self._assert_single_release(sender, "key")
                key_out[sender] = sh

        sig = ck.sign(self.signing, b"vanguard-release|" + digest + int(self.id).to_bytes(4, "big"))

        return ShareRelease(self.id, self.round_no, self_out, key_out, sig)

    def _assert_single_release(self, target: int, kind: str) -> None:
        prior = self._released_targets.get(target)
        if prior is not None and prior != kind:
            raise ProtocolViolation(f"refusing to release both seed and key shares for client {target}")

        self._released_targets[target] = kind
                         