from __future__ import annotations
import argparse
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vanguard_fl.privacy import (PrivacyAccountant, default_indicator_std, honest_noise_cohort, noise_rng,
                                 rdp_skellam, sample_skellam)
from vanguard_fl.config import default_min_cohort
from vanguard_fl.protocol.quantize import AdaptiveClipper


def run(n_clients, rounds, target, lr, initial_clip, indicator_std, seed, delta, norm_median, norm_spread):
    rng = np.random.default_rng(seed)
    noise = noise_rng(seed + 1)
    cohort = honest_noise_cohort(default_min_cohort(n_clients), n_clients, 0.2)
    exact = AdaptiveClipper(initial_clip, "quantile", target, lr)
    noised = AdaptiveClipper(initial_clip, "quantile", target, lr)
    accountant = PrivacyAccountant(delta)
    rows = []
    for r in range(1, rounds + 1):
        norms = norm_median * np.exp(norm_spread * rng.standard_normal(n_clients))
        true_q = float(np.quantile(norms, target))
        bits_exact = int((norms <= exact.clip).sum())
        bits_noised = int((norms <= noised.clip).sum())
        noisy_sum = bits_noised + int(sample_skellam(noise, n_clients * indicator_std ** 2 / cohort, 1)[0])
        exact.update(bits_exact / n_clients)
        noised.update(noisy_sum / n_clients)
        eps = accountant.spend(rdp_skellam(1.0, 1.0, indicator_std ** 2))
        rows.append({"round": r, "true_quantile": true_q, "clip_exact": exact.clip, "clip_noised": noised.clip,
                     "relative_gap_exact": abs(exact.clip - true_q) / true_q,
                     "relative_gap_noised": abs(noised.clip - true_q) / true_q,
                     "indicator_std": indicator_std, "indicator_epsilon": eps})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Does the quantile clipper still converge with a noised indicator?")
    ap.add_argument("--clients", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--target-quantile", type=float, default=0.5)
    ap.add_argument("--clip-lr", type=float, nargs="+", default=[0.2, 0.1])
    ap.add_argument("--initial-clip", type=float, default=0.1)
    ap.add_argument("--indicator-std", type=float, nargs="+", default=None)
    ap.add_argument("--norm-median", type=float, default=1.0)
    ap.add_argument("--norm-spread", type=float, default=0.3)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/clip_convergence.csv")
    args = ap.parse_args()

    cohort = honest_noise_cohort(default_min_cohort(args.clients), args.clients, 0.2)
    stds = args.indicator_std or [default_indicator_std(cohort), 2 * default_indicator_std(cohort),
                                  4 * default_indicator_std(cohort)]
    all_rows = []
    for lr in args.clip_lr:
        for std in stds:
            rows = run(args.clients, args.rounds, args.target_quantile, lr, args.initial_clip, std, args.seed,
                       args.delta, args.norm_median, args.norm_spread)
            for row in rows:
                row["clip_lr"] = lr
            all_rows.extend(rows)
            tail = rows[-10:]
            print(f"lr={lr:<5} indicator std={std:5.2f}: last-10 gap exact "
                  f"{np.mean([x['relative_gap_exact'] for x in tail]):.3f}  noised "
                  f"{np.mean([x['relative_gap_noised'] for x in tail]):.3f}  "
                  f"indicator epsilon {rows[-1]['indicator_epsilon']:.2f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
