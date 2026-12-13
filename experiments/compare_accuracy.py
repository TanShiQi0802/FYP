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

from comparison import ALL_LABELS, BASELINES, Infeasible, resolve
from comparison.dp import calibrate_for_epsilon
from comparison.engine import indicator_std_for
from comparison.trainer import ComparisonTrainer
from vanguard_fl.ml.data import client_loaders, load_mnist, partition_dirichlet, partition_iid
from vanguard_fl.ml.models import SmallCNN, n_params

ROUND_FIELDS = ["baseline", "target_epsilon", "noise_multiplier", "round_no", "ok", "reason", "accuracy", "loss",
                "epsilon", "n_included", "clip", "fraction_within_clip", "seconds_local_training", "seconds_crypto",
                "bytes_up", "bytes_down"]


def plan_runs(args, dim):
    total_dropout = args.dropout + args.late_dropout
    runs = []
    for label in args.baselines:
        try:
            setup = resolve(label, args.clients, total_dropout, args.corruption)
        except Infeasible as exc:
            print(f"[{label}] skipped -- infeasible: {exc}")
            continue
        privacy = BASELINES[label].privacy
        if privacy == "none":
            runs.append((label, setup, None, 0.0, None))
            continue
        if privacy == "local" and args.clip_strategy == "quantile":
            print(f"[{label}] skipped -- local DP cannot use the quantile clip strategy")
            continue
        ind = indicator_std_for(setup, args.clip_strategy, args.indicator_std)
        for eps in args.epsilon:
            z = args.noise_multiplier
            if z is None:
                try:
                    z = calibrate_for_epsilon(setup, eps, rounds=args.rounds, delta=args.delta, dim=dim,
                                              sparsity=args.sparsity, clip=args.clip, indicator_std=ind)
                except ValueError:
                    print(f"[{label}] skipped eps={eps:g} -- the noised clip indicator (std {ind}) alone spends "
                          f"more than that over {args.rounds} rounds; raise --indicator-std or use "
                          f"--clip-strategy fixed")
                    continue
            runs.append((label, setup, eps, z, ind))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="MNIST accuracy for every baseline on the same data and initial model.")
    ap.add_argument("--baselines", nargs="+", default=list(ALL_LABELS), choices=ALL_LABELS)
    ap.add_argument("--epsilon", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--noise-multiplier", type=float, default=None)
    ap.add_argument("--indicator-std", type=float, default=None)
    ap.add_argument("--clients", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--sparsity", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--clip-strategy", default="fixed", choices=["fixed", "decay", "quantile"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--late-dropout", type=float, default=0.0)
    ap.add_argument("--corruption", type=float, default=0.2)
    ap.add_argument("--non-iid", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--no-error-feedback", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", default="experiments/results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    train_set, test_set = load_mnist(args.data_root)
    labels = np.array(train_set.targets)
    part = (partition_dirichlet(labels, args.clients, args.alpha, args.seed)
            if args.non_iid else partition_iid(len(train_set), args.clients, args.seed))
    test_loader = DataLoader(test_set, batch_size=512)
    dim = n_params(SmallCNN())
    runs = plan_runs(args, dim)

    os.makedirs(args.out_dir, exist_ok=True)
    round_rows, summary = [], []
    for label, setup, eps, z, ind in runs:
        tag = label + (f" eps={eps:g} z={z:.3f}" if eps is not None else "")
        print(f"\n=== {tag}: {setup.baseline.name}  k={setup.degree} t={setup.threshold} ({setup.rule}) ===")
        loaders = client_loaders(train_set, part, args.batch_size, args.seed)
        trainer = ComparisonTrainer(
            label, loaders, test_loader, n_clients=args.clients, local_epochs=args.local_epochs, lr=args.lr,
            device=args.device, seed=args.seed, setup=setup, sparsity=args.sparsity, clip=args.clip,
            clip_strategy=args.clip_strategy, dropout=args.dropout, late_dropout=args.late_dropout,
            corruption_fraction=args.corruption, noise_multiplier=z, indicator_std=ind, delta=args.delta,
            error_feedback=not args.no_error_feedback)
        logs = trainer.train(args.rounds)

        for log in logs:
            round_rows.append({"baseline": label, "target_epsilon": "" if eps is None else eps,
                               "noise_multiplier": z, **{f: getattr(log, f) for f in ROUND_FIELDS[3:]}})
        ok = [l for l in logs if l.ok]
        summary.append({
            "baseline": label, "name": setup.baseline.name, "degree": setup.degree, "threshold": setup.threshold,
            "clients": args.clients, "dropout": args.dropout, "sparsity": args.sparsity,
            "non_iid": args.non_iid, "target_epsilon": "" if eps is None else eps, "noise_multiplier": z,
            "final_epsilon": logs[-1].epsilon if logs else 0.0,
            "final_accuracy": ok[-1].accuracy if ok else float("nan"),
            "best_accuracy": max((l.accuracy for l in ok), default=float("nan")),
            "aborted_rounds": len(logs) - len(ok), "rounds": len(logs),
            "mean_seconds_local_training": float(np.mean([l.seconds_local_training for l in logs])),
            "mean_seconds_aggregation": float(np.mean([l.seconds_crypto for l in logs])),
            "mean_bytes_up_per_client": (float(np.mean([l.bytes_up for l in ok])) / args.clients
                                         if ok else float("nan")),
        })
        if ok:
            print(f"[{tag}] final accuracy {ok[-1].accuracy:.4f}  best {summary[-1]['best_accuracy']:.4f}  "
                  f"epsilon {logs[-1].epsilon:.2f}  aborted {len(logs) - len(ok)}/{len(logs)}")

    suffix = f"_{args.tag}" if args.tag else ""

    def dump(name, rows, fields):
        path = os.path.join(args.out_dir, f"{name}{suffix}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")

    if round_rows:
        dump("compare_accuracy_rounds", round_rows, ROUND_FIELDS)
        dump("compare_accuracy_summary", summary, list(summary[0]))
        with open(os.path.join(args.out_dir, f"compare_accuracy_args{suffix}.json"), "w") as fh:
            json.dump({**vars(args), "model_dim": dim}, fh, indent=2)


if __name__ == "__main__":
    main()
