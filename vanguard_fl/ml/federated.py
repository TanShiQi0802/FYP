from __future__ import annotations
import copy
import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from ..config import ProtocolConfig
from ..privacy import PrivacyAccountant
from ..protocol.beacon import make_beacon_source, randk_seed
from ..protocol.client import Client
from ..protocol.quantize import AdaptiveClipper, Quantizer
from ..protocol.round import SecureAggregationRound
from ..protocol.server import Server
from ..protocol.sparsify import densify, plan
from .models import SmallCNN, flatten_params, load_flat_params, n_params

@dataclass
class RoundLog:
    round_no: int
    ok: bool
    reason: str = ""
    accuracy: float = float("nan")
    loss: float = float("nan")
    n_included: int = 0
    clip: float = float("nan")
    fraction_within_clip: float = float("nan")
    seconds_local_training: float = 0.0
    seconds_crypto: float = 0.0
    bytes_up: float = 0.0
    bytes_down: float = 0.0
    epsilon: float = 0.0
    stats: Dict[str, float] = field(default_factory=dict)


class FederatedTrainer:
    def __init__(self, config: ProtocolConfig, client_loaders: Dict[int, "torch.utils.data.DataLoader"], test_loader: Optional["torch.utils.data.DataLoader"] = None,
                 local_epochs: int = 1, lr: float = 0.05, device: str = "cpu", error_feedback: bool = True, stable_beacon: bool = False, beacon_provider: Optional[Callable[[int], bytes]] = None, planned_rounds: Optional[int] = None) -> None:
        self.cfg = config
        self.device = torch.device(device)
        self.loaders = client_loaders
        self.test_loader = test_loader
        self.local_epochs = local_epochs
        self.lr = lr
        self.error_feedback = error_feedback
        torch.manual_seed(config.seed)
        self.model = SmallCNN().to(self.device)
        self.dim = n_params(self.model)

        degree, threshold = config.resolved_degree(), config.resolved_threshold()

        if beacon_provider is None:
            run_salt = secrets.token_bytes(32)

            def beacon_provider(round_no: int) -> bytes:
                return hashlib.sha256(run_salt + int(round_no).to_bytes(8, "big")).digest()

        source = make_beacon_source(config.beacon_source, provider=beacon_provider)
        beacon = secrets.token_bytes(32) if stable_beacon else None

        self.server = Server(degree, threshold, fixed_beacon=beacon, beacon_source=None if stable_beacon else source, min_cohort=config.resolved_min_cohort(), min_survival_fraction=config.min_survival_fraction)

        ids = sorted(self.loaders)[:config.n_clients]
        self.clients = [Client(cid, self.server.signing.public_bytes, beacon_source=None if stable_beacon else source, corruption_fraction=config.corruption_fraction, failure_prob=config.failure_prob, min_cohort=config.resolved_min_cohort(), min_survival_fraction=config.min_survival_fraction)
                        for cid in ids]
        self.client_ids = ids
        self.round_driver = SecureAggregationRound(self.server, self.clients, config.sparsity)
        self.clipper = AdaptiveClipper(config.clip, config.clip_strategy, config.clip_target_quantile, config.clip_lr, config.clip_decay)
        self.noise_multiplier = config.resolved_noise_multiplier(self.dim, planned_rounds)
        private = self.noise_multiplier > 0
        self.quantizer = Quantizer(clip=config.clip, n_clients=len(ids), modulus=config.modulus, noise_multiplier=self.noise_multiplier, noise_cohort=config.resolved_noise_cohort(), indicator_std=config.resolved_indicator_std(), send_indicator=config.send_indicator or not private)
        self.accountant = PrivacyAccountant(config.delta)
        self.residual: Dict[int, np.ndarray] = {cid: np.zeros(self.dim, dtype=np.float64) for cid in ids}
        self.rng = np.random.default_rng(config.seed)
        self.logs: List[RoundLog] = []

    def _local_update(self, cid: int, global_flat: np.ndarray) -> np.ndarray:
        local = copy.deepcopy(self.model).to(self.device)
        load_flat_params(local, global_flat)
        local.train()
        opt = torch.optim.SGD(local.parameters(), lr=self.lr, momentum=0.9)
        for _ in range(self.local_epochs):
            for x, y in self.loaders[cid]:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                F.cross_entropy(local(x), y).backward()
                opt.step()
        delta = flatten_params(local).astype(np.float64) - global_flat.astype(np.float64)

        if self.error_feedback:
            delta = delta + self.residual[cid]

        return delta

    def _draw_dropouts(self) -> tuple[set, set]:
        n = len(self.client_ids)
        early = int(round(n * self.cfg.dropout_rate))
        late = int(round(n * self.cfg.late_dropout_rate))
        perm = self.rng.permutation(self.client_ids)
        return set(perm[:early].tolist()), set(perm[early: early + late].tolist())

    def run_round(self, round_no: int) -> RoundLog:
        global_flat = flatten_params(self.model).astype(np.float64)
        self.quantizer.refresh(clip=self.clipper.clip, n_clients=len(self.client_ids))
        drop_p, drop_r = self._draw_dropouts()
        t0 = time.perf_counter()
        deltas: Dict[int, np.ndarray] = {}

        for cid in self.client_ids:
            if cid in drop_p:
                continue
            deltas[cid] = self._local_update(cid, global_flat)

        t_train = time.perf_counter() - t0

        t1 = time.perf_counter()
        result = self.round_driver.run(round_no=round_no, weights=global_flat.astype(np.float32), gradient_fn=lambda cid: deltas[cid], quantizer=self.quantizer, clip=self.clipper.clip, drop_before_payload=drop_p, drop_before_release=drop_r)

        t_crypto = time.perf_counter() - t1

        indices, _ = plan(self.dim, self.cfg.sparsity, randk_seed(self.server.setup.beacon, round_no), round_no)

        log = RoundLog(round_no=round_no, ok=result.ok, reason=result.reason, n_included=result.n_included, clip=self.clipper.clip, seconds_local_training=t_train, seconds_crypto=t_crypto, stats=dict(result.stats))
        log.bytes_up = result.stats.get("bytes_up", 0.0)
        log.bytes_down = result.stats.get("bytes_down", 0.0)

        if not result.ok:
            log.epsilon = self.accountant.epsilon
            self.logs.append(log)
            return log

        mean_sparse = result.aggregate / max(result.n_included, 1)
        update = densify(mean_sparse, indices, self.dim)
        load_flat_params(self.model, (global_flat + update).astype(np.float32))

        if self.error_feedback:
            mask = np.zeros(self.dim, dtype=bool)
            mask[indices] = True
            for cid, d in deltas.items():
                r = d.copy()
                r[mask] = 0.0
                self.residual[cid] = r

        if result.fraction_within_clip is not None:
            log.fraction_within_clip = result.fraction_within_clip
        self.clipper.update(result.fraction_within_clip)
        log.epsilon = self.accountant.spend(self.quantizer.round_rdp(len(indices)))

        if self.test_loader is not None:
            log.loss, log.accuracy = self.evaluate()
        self.logs.append(log)
        return log

    def train(self, rounds: int, verbose: bool = True) -> List[RoundLog]:
        for r in range(1, rounds + 1):
            log = self.run_round(r)
            if verbose:
                if log.ok:
                    print(f"round {r:3d} acc {log.accuracy:6.4f} loss {log.loss:6.4f}  "
                          f"n={log.n_included:4d}  clip {log.clip:6.3f}  "
                          f"train {log.seconds_local_training:6.2f}s  "
                          f"crypto {log.seconds_crypto:6.2f}s  "
                          f"up {log.bytes_up/1e6:7.2f}MB"
                          + (f"  eps {log.epsilon:6.2f}" if log.epsilon else ""))
                else:
                    print(f"round {r:3d} ABORTED: {log.reason}")

        return self.logs

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float]:
        self.model.eval()
        loss, correct, total = 0.0, 0, 0
        for x, y in self.test_loader:
            x, y = x.to(self.device), y.to(self.device)
            out = self.model(x)
            loss += float(F.cross_entropy(out, y, reduction="sum"))
            correct += int((out.argmax(1) == y).sum())
            total += y.numel()

        return loss / max(total, 1), correct / max(total, 1)
                    