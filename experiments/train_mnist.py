from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from vanguard_fl.config import ProtocolConfig, recommend_parameters
from vanguard_fl.ml.data import (client_loaders, load_mnist, partition_dirichlet,
                                 partition_iid)
from vanguard_fl.ml.federated import FederatedTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--sparsity", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--clip-strategy", default="quantile",
                    choices=["quantile", "decay", "fixed"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--late-dropout", type=float, default=0.0)
    ap.add_argument("--degree", type=int, default=None)
    ap.add_argument("--threshold", type=int, default=None)
    ap.add_argument("--corruption", type=float, default=0.2,
                    help="gamma: assumed colluding fraction, for the tail bounds")
    ap.add_argument("--min-cohort", type=int, default=None,
                    help="L: refuse to release shares into a smaller cohort")
    ap.add_argument("--min-survival-fraction", type=float, default=0.5)
    ap.add_argument("--beacon-source", default="external",
                    choices=["external", "commit_reveal", "server"])
    ap.add_argument("--stable-beacon", action="store_true",
                    help="pin one beacon for the whole run: INSECURE, for "
                         "measuring the Lagrange cache benefit only")
    ap.add_argument("--non-iid", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--no-error-feedback", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--noise-multiplier", type=float, default=0.0,
                    help="distributed Skellam noise: total std on the aggregate is z * clip (0 = no DP)")
    ap.add_argument("--target-epsilon", type=float, default=None,
                    help="calibrate the noise so the run spends this epsilon over --rounds")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--indicator-std", type=float, default=None,
                    help="noise std on the clip-indicator count (quantile clipping with DP)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    degree, threshold = args.degree, args.threshold
    if degree is None or threshold is None:
        try:
            k, t = recommend_parameters(args.clients, args.dropout + args.late_dropout,
                                        corruption_fraction=args.corruption)
            degree = degree if degree is not None else k
            threshold = threshold if threshold is not None else t
        except ValueError as exc:
            raise SystemExit(f"parameter search failed: {exc}")

    cfg = ProtocolConfig(
        n_clients=args.clients, degree=degree, threshold=threshold,
        sparsity=args.sparsity, clip=args.clip, clip_strategy=args.clip_strategy,
        dropout_rate=args.dropout, late_dropout_rate=args.late_dropout,
        corruption_fraction=args.corruption, min_cohort=args.min_cohort,
        min_survival_fraction=args.min_survival_fraction,
        beacon_source=args.beacon_source, noise_multiplier=args.noise_multiplier,
        target_epsilon=args.target_epsilon, delta=args.delta, indicator_std=args.indicator_std,
        seed=args.seed)
    for w in cfg.safety_report():
        print(f"[warning] {w}")

    train_set, test_set = load_mnist(args.data_root)
    labels = np.array(train_set.targets)
    part = (partition_dirichlet(labels, args.clients, args.alpha, args.seed)
            if args.non_iid else partition_iid(len(train_set), args.clients, args.seed))
    loaders = client_loaders(train_set, part, args.batch_size, args.seed)
    test_loader = DataLoader(test_set, batch_size=512)

    trainer = FederatedTrainer(cfg, loaders, test_loader,
                               local_epochs=args.local_epochs, lr=args.lr,
                               device=args.device,
                               error_feedback=not args.no_error_feedback,
                               stable_beacon=args.stable_beacon,
                               planned_rounds=args.rounds)
    print(f"model dim {trainer.dim}  clients {len(trainer.client_ids)}  "
          f"degree {degree}  threshold {threshold}  device {args.device}")
    print(f"admission: L={cfg.resolved_min_cohort()} "
          f"lambda={cfg.min_survival_fraction}  gamma={cfg.corruption_fraction}  "
          f"beacon={'FIXED (insecure)' if args.stable_beacon else cfg.beacon_source}")
    if trainer.noise_multiplier > 0:
        print(f"distributed DP: noise multiplier {trainer.noise_multiplier:.3f}  "
              f"noise cohort {cfg.resolved_noise_cohort()}  delta {cfg.delta}")
    logs = trainer.train(args.rounds)

    out = args.out or (
        f"experiments/results/mnist_n{args.clients}_s{args.sparsity}"
        f"_d{args.dropout}_{'noniid' if args.non_iid else 'iid'}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fields = ["round_no", "ok", "reason", "accuracy", "loss", "n_included", "clip",
              "fraction_within_clip", "seconds_local_training", "seconds_crypto",
              "bytes_up", "bytes_down", "epsilon"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for log in logs:
            w.writerow({f: getattr(log, f) for f in fields})

    meta = out.replace(".csv", ".json")
    with open(meta, "w") as fh:
        json.dump({**vars(args), "degree": degree, "threshold": threshold,
                   "model_dim": trainer.dim, "noise_multiplier": trainer.noise_multiplier,
                   "final_epsilon": logs[-1].epsilon if logs else 0.0,
                   "aborted_rounds": sum(1 for l in logs if not l.ok)}, fh, indent=2)

    ok = [l for l in logs if l.ok]
    if ok:
        print(f"\nfinal accuracy {ok[-1].accuracy:.4f}   "
              f"best {max(l.accuracy for l in ok):.4f}   "
              f"aborted rounds {len(logs)-len(ok)}/{len(logs)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
