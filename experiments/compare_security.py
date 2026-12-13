from __future__ import annotations
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparison import ALL_LABELS, BASELINES, Infeasible, resolve
from comparison.security import ATTACKS, abort_rate, differencing_attack

SECURE = [b for b in ALL_LABELS if BASELINES[b].secure and BASELINES[b].privacy == "none"]


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def params_table(clients, dropouts, gamma, eps):
    rows = []
    print(f"\n== exposure: (k, t) per rule, and what a coalition of {gamma:.0%} of clients can do ==")
    for n in clients:
        for d in dropouts:
            for label in SECURE:
                row = {"baseline": label, "name": BASELINES[label].name, "n_clients": n, "dropout": d,
                       "gamma": gamma, "feasible": True, "degree": "", "threshold": "", "exposure_prob": "",
                       "expected_exposed_clients": "", "per_client_robustness_failure": "",
                       "round_abort_bound": "", "rule": ""}
                try:
                    s = resolve(label, n, d, gamma, eps)
                except Infeasible:
                    row.update(feasible=False, rule="no (k, t) meets both tail bounds")
                    rows.append(row)
                    print(f"  {label} N={n:5d} drop={d:.0%}: infeasible")
                    continue
                p = s.exposure_probability()
                r = s.robustness_failure()
                row.update(degree=s.degree, threshold=s.threshold, exposure_prob=p, expected_exposed_clients=n * p,
                           per_client_robustness_failure=r, round_abort_bound=min(1.0, n * r), rule=s.rule)
                rows.append(row)
                print(f"  {label} N={n:5d} drop={d:.0%}: k={s.degree:4d} t={s.threshold:4d}  "
                      f"P[coalition >= t]={p:.2e}  ~{n * p:7.2f} clients exposed")
    return rows


def abort_table(mc_clients, design_dropout, test_dropouts, gamma, eps, trials):
    rows = []
    print(f"\n== abort rate: parameters chosen for {design_dropout:.0%} dropout, {trials} rounds per point ==")
    for n in mc_clients:
        for label in SECURE:
            try:
                s = resolve(label, n, design_dropout, gamma, eps)
            except Infeasible:
                print(f"  {label} N={n}: infeasible at design dropout {design_dropout:.0%}")
                continue
            for admission in (True, False):
                rates = []
                for d in test_dropouts:
                    a = abort_rate(s, d, trials, admission=admission)
                    rates.append(a)
                    rows.append({"baseline": label, "name": s.baseline.name, "n_clients": n, "degree": s.degree,
                                 "threshold": s.threshold, "min_cohort": s.min_cohort if admission else 0,
                                 "admission_check": admission, "design_dropout": design_dropout,
                                 "actual_dropout": d, "trials": trials, "abort_rate": a})
                flag = "with   |S|>=L" if admission else "without      "
                print(f"  {label} N={n:5d} k={s.degree:4d} t={s.threshold:4d} {flag}: "
                      + " ".join(f"{d:.0%}:{a:.2f}" for d, a in zip(test_dropouts, rates)))
    return rows


def attack_table(n, gamma, eps):
    rows = []
    print(f"\n== attacks at N={n}, zero dropout ==")
    for label in ALL_LABELS:
        try:
            s = resolve(label, n, 0.0, gamma, eps)
        except Infeasible:
            print(f"  {label}: infeasible at N={n}")
            continue
        for key, attack in ATTACKS.items():
            res = attack(s)
            note = ""
            if label == "B1" and key == "low_threshold":
                note = ("Bonawitz fixes t out of band; B1's clients do not check t against a local floor, so this row describes "
                        "the implementation, not the paper")
            rows.append({"baseline": label, "name": s.baseline.name, "n_clients": n, "degree": s.degree,
                         "threshold": s.threshold, "attack": res.attack, "outcome": res.outcome,
                         "cosine_similarity": "" if res.cosine is None else res.cosine, "detail": res.detail,
                         "note": note})
            cos = f"  (cosine {res.cosine:.6f})" if res.cosine is not None else ""
            print(f"  {label} {res.attack:48s} {res.outcome:9s}{cos}")
    return rows


def differencing_table(labels, n, design_dropout, pairs, gamma, eps, noise_multiplier):
    rows = []
    print(f"\n== cross-round differencing at N={n}: the server drops one victim every other round ==")
    for label in labels:
        try:
            s = resolve(label, n, design_dropout, gamma, eps)
        except Infeasible:
            print(f"  {label}: infeasible")
            continue
        out = differencing_attack(s, pairs=pairs, noise_multiplier=noise_multiplier)
        for r in out:
            rows.append({"baseline": label, "name": s.baseline.name, "n_clients": n, **r})
        last = out[-1]
        print(f"  {label}: cosine with the victim's update after {last['pairs']} pairs = {last['cosine']:.3f}  "
              f"(epsilon {last['epsilon']:.1f})")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Exposure, abort rate, attacks and differencing for every baseline.")
    ap.add_argument("--clients", type=int, nargs="+", default=[24, 50, 100, 500, 1000])
    ap.add_argument("--dropout", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    ap.add_argument("--corruption", type=float, default=0.2)
    ap.add_argument("--failure-prob", type=float, default=1e-6)
    ap.add_argument("--mc-clients", type=int, nargs="+", default=[100, 500])
    ap.add_argument("--design-dropout", type=float, default=0.1)
    ap.add_argument("--test-dropout", type=float, nargs="+",
                    default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5])
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--attack-n", type=int, default=24)
    ap.add_argument("--diff-n", type=int, default=50)
    ap.add_argument("--diff-pairs", type=int, default=20)
    ap.add_argument("--diff-baselines", nargs="+", default=["B0", "B3", "B4", "B5"], choices=ALL_LABELS)
    ap.add_argument("--noise-multiplier", type=float, default=1.0)
    ap.add_argument("--skip", nargs="*", default=[], choices=["params", "abort", "attacks", "differencing"])
    ap.add_argument("--out-prefix", default="experiments/results/compare_security")
    args = ap.parse_args()

    if "params" not in args.skip:
        write_csv(f"{args.out_prefix}_params.csv",
                  params_table(args.clients, args.dropout, args.corruption, args.failure_prob))
    if "abort" not in args.skip:
        write_csv(f"{args.out_prefix}_abort.csv",
                  abort_table(args.mc_clients, args.design_dropout, args.test_dropout, args.corruption,
                              args.failure_prob, args.trials))
    if "attacks" not in args.skip:
        write_csv(f"{args.out_prefix}_attacks.csv", attack_table(args.attack_n, args.corruption, args.failure_prob))
    if "differencing" not in args.skip:
        write_csv(f"{args.out_prefix}_differencing.csv",
                  differencing_table(args.diff_baselines, args.diff_n, args.design_dropout, args.diff_pairs,
                                     args.corruption, args.failure_prob, args.noise_multiplier))


if __name__ == "__main__":
    main()
