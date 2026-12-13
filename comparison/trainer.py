from __future__ import annotations
import copy
import time
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from vanguard_fl.ml.models import SmallCNN, flatten_params, load_flat_params, n_params
from .engine import ComparisonEngine, EngineLog


class ComparisonTrainer:
    def __init__(self, label: str, client_loaders: Dict[int, "torch.utils.data.DataLoader"],
                 test_loader: Optional["torch.utils.data.DataLoader"] = None, *, n_clients: Optional[int] = None,
                 local_epochs: int = 1, lr: float = 0.05, device: str = "cpu", seed: int = 0,
                 **engine_kwargs) -> None:
        self.device = torch.device(device)
        self.loaders = client_loaders
        self.test_loader = test_loader
        self.local_epochs = local_epochs
        self.lr = lr
        torch.manual_seed(seed)
        self.model = SmallCNN().to(self.device)
        self.dim = n_params(self.model)
        ids = sorted(self.loaders)[:n_clients] if n_clients else sorted(self.loaders)
        self.client_ids = ids
        self.engine = ComparisonEngine(label, ids, self.dim, seed=seed, **engine_kwargs)
        self.logs: List[EngineLog] = []

    @property
    def setup(self):
        return self.engine.setup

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
        return flatten_params(local).astype(np.float64) - global_flat

    def run_round(self, round_no: int) -> EngineLog:
        global_flat = flatten_params(self.model).astype(np.float64)
        drop_p, drop_r = self.engine.draw_dropouts()
        t0 = time.perf_counter()
        deltas = {cid: self.engine.with_residual(cid, self._local_update(cid, global_flat))
                  for cid in self.client_ids if cid not in drop_p}
        t_train = time.perf_counter() - t0
        log, new_global = self.engine.run_round(round_no, global_flat, deltas, drop_p, drop_r)
        log.seconds_local_training = t_train
        if new_global is not None:
            load_flat_params(self.model, new_global.astype(np.float32))
            if self.test_loader is not None:
                log.loss, log.accuracy = self.evaluate()
        self.logs.append(log)
        return log

    def train(self, rounds: int, verbose: bool = True) -> List[EngineLog]:
        tag = self.setup.label
        for r in range(1, rounds + 1):
            log = self.run_round(r)
            if not verbose:
                continue
            if log.ok:
                eps = f"  eps {log.epsilon:6.2f}" if log.epsilon else ""
                print(f"[{tag}] round {r:3d}  acc {log.accuracy:6.4f}  loss {log.loss:6.4f}  "
                      f"n={log.n_included:4d}  clip {log.clip:6.3f}  train {log.seconds_local_training:6.2f}s  "
                      f"agg {log.seconds_crypto:6.2f}s  up {log.bytes_up / 1e6:7.2f}MB{eps}")
            else:
                print(f"[{tag}] round {r:3d}  ABORTED: {log.reason}")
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
