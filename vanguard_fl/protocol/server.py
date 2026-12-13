from __future__ import annotations
import hashlib
import math
import secrets
import time
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence
import numpy as np
from ..crypto import keys as ck
from ..crypto.field import field_to_bytes
from ..crypto.prg import prg_vector
from ..crypto.shamir import LagrangeCache
from ..crypto.keys import keypair_from_private_int
from ..config import default_min_cohort
from ..privacy import signed_mod
from .beacon import randk_seed
from .client import pair_label, pair_sign, roster_message, self_label, setup_message
from .messages import (
    KeyAdvert,
    MaskedPayload,
    ModelBroadcast,
    RosterAnnouncement,
    RoundResult,
    SetupBroadcast,
    ShareMessage,
    ShareRelease,
)
from .quantize import Quantizer
from .topology import Topology

def model_hash(weights: np.ndarray, round_no: int) -> bytes:
    h = hashlib.sha256()
    h.update(b"vanguard-model|")
    h.update(int(round_no).to_bytes(8, "big"))
    h.update(np.ascontiguousarray(weights, dtype=np.float32).tobytes())
    return h.digest()

class Server:
    def __init__(self, degree: int, threshold: int, fixed_beacon: Optional[bytes] = None, beacon_source=None, min_cohort: Optional[int] = None, min_survival_fraction: float = 0.5) -> None:
        self.signing = ck.gen_signing_keypair()
        self.degree = degree
        self.threshold = threshold
        self.beacon_source = beacon_source
        self.fixed_beacon = fixed_beacon
        self.min_cohort = min_cohort
        self.min_survival_fraction = min_survival_fraction
        self.lagrange = LagrangeCache()
        self.round_no = -1
        self.setup: Optional[SetupBroadcast] = None
        self.topology: Optional[Topology] = None
        self.broadcast: Optional[ModelBroadcast] = None
        self.accepted: Dict[int, MaskedPayload] = {}
        self.rejected: Dict[int, str] = {}
        self.timings: Dict[str, float] = {}
        self.bytes_up = 0
        self.bytes_down = 0

    def open_round(self, adverts: Sequence[KeyAdvert], round_no: int, reveals: Optional[Dict[int, bytes]] = None) -> SetupBroadcast:
        self.round_no = round_no
        self.accepted, self.rejected = {}, {}
        self.timings, self.bytes_up, self.bytes_down = {}, 0, 0
        t0 = time.perf_counter()

        roster = sorted(a.client_id for a in adverts)
        by_id = {a.client_id: a for a in adverts}
        reveals = dict(reveals or {})

        if self.beacon_source is not None:
            if getattr(self.beacon_source, "needs_reveals", False):
                beacon = self.beacon_source.for_round(round_no, reveals)
            else:
                beacon = self.beacon_source.for_round(round_no)

        else:
            beacon = self.fixed_beacon or secrets.token_bytes(32)

        degree = min(self.degree, len(roster) - 1)
        threshold = min(self.threshold, degree)
        min_cohort = self.min_cohort if self.min_cohort is not None else default_min_cohort(len(roster))

        setup = SetupBroadcast(round_no=round_no, roster=roster, beacon=beacon, degree=degree, threshold=threshold, adverts=by_id, min_cohort=min_cohort, min_survival_fraction=self.min_survival_fraction, reveals=reveals)
        setup.signature = ck.sign(self.signing, setup_message(round_no, roster, beacon, degree, threshold, min_cohort, self.min_survival_fraction),)

        self.setup = setup
        self.topology = Topology(roster, beacon, degree)
        self.bytes_up += sum(a.nbytes() for a in adverts)
        self.timings['phase1_setup'] = time.perf_counter() - t0
        return setup

    def deliver_setup(self, setup: SetupBroadcast) -> Dict[int, SetupBroadcast]:
        t0 = time.perf_counter()
        views: Dict[int, SetupBroadcast] = {}
        if getattr(self.beacon_source, "needs_reveals", False):
            views = {cid: setup for cid in setup.roster}
        else:
            graph = Topology(setup.roster, setup.beacon, setup.degree)
            for cid in setup.roster:
                wanted = graph.neighbors(cid)
                views[cid] = replace(setup, adverts={v: setup.adverts[v] for v in wanted if v in setup.adverts})
        self.bytes_down += sum(v.nbytes() for v in views.values())
        self.timings["phase1_setup"] = self.timings.get("phase1_setup", 0.0) + time.perf_counter() - t0
        return views

    def route_shares(self, messages: Iterable[ShareMessage]) -> Dict[int, List[ShareMessage]]:
        out: Dict[int, List[ShareMessage]] = {}
        total = 0
        for m in messages:
            out.setdefault(m.receiver, []).append(m)
            total += m.nbytes()
        self.bytes_up += total
        self.bytes_down += total
        return out

    def broadcast_model(self, weights: np.ndarray, clip: float) -> ModelBroadcast:
        self.broadcast = ModelBroadcast(round_no=self.round_no, weights=weights, model_hash=model_hash(weights, self.round_no), sparsity_seed=randk_seed(self.setup.beacon, self.round_no), clip=clip)
        self.bytes_down += self.broadcast.nbytes() * len(self.setup.roster)
        return self.broadcast

    def collect(self, payloads: Sequence[MaskedPayload]) -> None:
        t0 = time.perf_counter()
        expected = self.broadcast.model_hash
        for p in payloads:
            self.bytes_up += p.nbytes()
            if p.round_no != self.round_no:
                self.rejected[p.client_id] = "wrong round"
                continue
            if p.model_hash != expected:
                self.rejected[p.client_id] = "model hash mismatch"
                continue
            msg = (b"vanguard-payload|" + p.round_no.to_bytes(8, "big") + p.model_hash + hashlib.sha256(p.vector.tobytes()).digest())
            advert = self.setup.adverts.get(p.client_id)
            if advert is None or not ck.verify(advert.signing_public, p.signature, msg):
                self.rejected[p.client_id] = "bad signature"
                continue
            self.accepted[p.client_id] = p
        self.timings["phase4_integrity"] = time.perf_counter() - t0

    def announce_roster(self) -> RosterAnnouncement:
        survivors = sorted(self.accepted)
        dropped = sorted(set(self.setup.roster) - set(survivors))
        sig = ck.sign(self.signing, roster_message(self.round_no, survivors, dropped))
        ann = RosterAnnouncement(self.round_no, survivors, dropped, sig)
        self.bytes_down += ann.nbytes() * len(self.setup.roster)
        return ann

    def aggregate(self, releases: Sequence[ShareRelease], quantizer: Quantizer) -> RoundResult:
        t0 = time.perf_counter()
        for r in releases:
            self.bytes_up += r.nbytes()

        survivors = sorted(self.accepted)
        if not survivors:
            return RoundResult(self.round_no, False, reason="no payloads accepted")
        dropped = sorted(set(self.setup.roster) - set(survivors))

        self_shares: Dict[int, Dict[int, int]] = {}
        key_shares: Dict[int, Dict[int, int]] = {}

        for r in releases:
            for target, sh in r.self_seed_shares.items():
                self_shares.setdefault(target, {})[r.client_id] = sh
            for target, sh in r.mask_key_shares.items():
                key_shares.setdefault(target, {})[r.client_id] = sh

        t = self.setup.threshold
        for u in survivors:
            if len(self_shares.get(u, {})) < t:
                return RoundResult(self.round_no, False, reason=(f"client {u} unrecoverable: {len(self_shares.get(u, {}))} of "
                                                                 f"{t} self-seed shares released"))

        for u in dropped:
            if any(v in self.accepted for v in self.topology.neighbors(u)):
                if len(key_shares.get(u, {})) < t:
                    return RoundResult(self.round_no, False, reason=(f"dropout {u} unrecoverable: {len(key_shares.get(u, {}))} of "
                                                                     f"{t} key shares released"))

        dim = next(iter(self.accepted.values())).vector.size
        total = np.zeros(dim, dtype=np.uint32)
        for p in self.accepted.values():
            total += p.vector

        for u in survivors:
            shares = dict(sorted(self_shares[u].items())[:t])
            seed = field_to_bytes(self.lagrange.reconstruct(shares))
            total = total - prg_vector(seed, dim, label=self_label(self.round_no))

        label = pair_label(self.round_no)
        for u in dropped:
            live_neighbours = [v for v in self.topology.neighbors(u) if v in self.accepted]
            if not live_neighbours:
                continue
            shares = dict(sorted(key_shares[u].items())[:t])
            sk_u = keypair_from_private_int(self.lagrange.reconstruct(shares))

            for v in live_neighbours:
                seed = ck.dh_agree(sk_u.private, self.setup.adverts[v].mask_public, label)
                m = prg_vector(seed, dim)
                if pair_sign(v, u) > 0:
                    total = total - m
                else:
                    total = total + m

        indicator_sum = signed_mod(int(total[-1]), quantizer.modulus) if quantizer.send_indicator else None
        aggregate = quantizer.decode(total[:-1])
        self.timings["phase4_reconstruct"] = time.perf_counter() - t0

        return RoundResult(round_no=self.round_no, ok=True, aggregate=aggregate, n_included=len(survivors), fraction_within_clip=None if indicator_sum is None else indicator_sum / max(len(survivors), 1), indicator_sum=indicator_sum, 
                           stats={
                               "bytes_up": float(self.bytes_up),
                               "bytes_down": float(self.bytes_down),
                               "n_dropped": float(len(dropped)),
                               "lagrange_hits": float(self.lagrange.hits),
                               "lagrange_misses": float(self.lagrange.misses),
                               **self.timings,
                           },)