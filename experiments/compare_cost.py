from __future__ import annotations
import argparse
import csv
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparison import ALL_LABELS, BASELINES, Infeasible, make_harness, resolve
from comparison.security import public_randomness
from vanguard_fl.protocol.beacon import randk_seed
from vanguard_fl.protocol.quantize import clip_l2
from vanguard_fl.protocol.sparsify import plan

MODEL_DIM = 18_378

FIELDS = ["baseline", "name", "n_clients", "degree", "threshold", "dropout", "sparsity", "dim", "rep", "ok",
          "reason", "n_included", "noise_multiplier", "noise_std", "quantisation_step", "max_abs_error",
          "wall_seconds", "client_seconds_mean", "client_seconds_max", "server_seconds", "setup_seconds", "integrity_seconds", "reconstruct_seconds", "bytes_up", "bytes_down",
          "bytes_up_per_client", "bytes_down_per_client"]


def one_setting(label, n, dropout, sparsity, dim, repeats, corruption, noise_multiplier, seed=0,
                failure_prob=1e-6):
    setup = resolve(label, n, dropout, corruption, failure_prob)
    rows = []
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        h = make_harness(setup, list(range(n)), public_randomness(b"bench|%d" % rep), sparsity=sparsity,
                         clip=1.0, noise_multiplier=noise_multiplier, failure_prob=failure_prob)
        grads = {i: rng.normal(0, 0.02, dim) for i in range(n)}
        weights = rng.normal(0, 1, dim).astype(np.float32)
        dropped = set(rng.permutation(n)[:int(round(n * dropout))].tolist())

        t0 = time.perf_counter()
        res = h.driver.run(1, weights, lambda i: grads[i], h.quantizer, 1.0, drop_before_payload=dropped)
        wall = time.perf_counter() - t0

        err = float("nan")
        if res.ok:
            idx, _ = plan(dim, sparsity, randk_seed(h.beacon(), 1), 1)
            want = sum(clip_l2(grads[i], 1.0)[0][idx] for i in range(n) if i not in dropped)
            err = float(np.abs(res.aggregate - want).max())

        privacy = setup.baseline.privacy
        if privacy == "distributed":
            noise_std = h.quantizer.aggregate_noise_std(res.n_included)
        elif privacy == "local":
            noise_std = noise_multiplier * np.sqrt(res.n_included)
        else:
            noise_std = 0.0
        step = 0.0 if not setup.baseline.secure else res.n_included / h.quantizer.scale

        up = res.stats.get("bytes_up", float("nan"))
        down = res.stats.get("bytes_down", float("nan"))
        rows.append({
            "baseline": label, "name": setup.baseline.name, "n_clients": n, "degree": setup.degree,
            "threshold": setup.threshold, "dropout": dropout, "sparsity": sparsity, "dim": dim, "rep": rep,
            "ok": res.ok, "reason": res.reason, "n_included": res.n_included,
            "noise_multiplier": noise_multiplier if privacy != "none" else 0.0, "noise_std": noise_std,
            "quantisation_step": step, "max_abs_error": err, "wall_seconds": wall,
            "client_seconds_mean": res.stats.get("client_seconds_mean", float("nan")),
            "client_seconds_max": res.stats.get("client_seconds_max", float("nan")),
            "server_seconds": res.stats.get("server_seconds", float("nan")),
            "setup_seconds": res.stats.get("phase1_setup", 0.0),
            "integrity_seconds": res.stats.get("phase4_integrity", 0.0),
            "reconstruct_seconds": res.stats.get("phase4_reconstruct", 0.0),
            "bytes_up": up, "bytes_down": down, "bytes_up_per_client": up / n, "bytes_down_per_client": down / n,
        })
    return rows


def skipped_row(label, n, dropout, sparsity, dim, reason):
    row = {f: "" for f in FIELDS}
    row.update(baseline=label, name=BASELINES[label].name, n_clients=n, dropout=dropout, sparsity=sparsity,
               dim=dim, ok=False, reason=reason)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Time and bytes per round for every baseline (no torch).")
    ap.add_argument("--baselines", nargs="+", default=list(ALL_LABELS), choices=ALL_LABELS)
    ap.add_argument("--clients", type=int, nargs="+", default=[100, 500, 1000])
    ap.add_argument("--dropout", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    ap.add_argument("--sparsity", type=float, nargs="+", default=[1.0, 0.25, 0.1])
    ap.add_argument("--dim", type=int, nargs="+", default=[MODEL_DIM])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--corruption", type=float, default=0.2)
    ap.add_argument("--noise-multiplier", type=float, default=1.0)
    ap.add_argument("--max-complete-n", type=int, default=200)
    ap.add_argument("--out", default="experiments/results/compare_cost.csv")
    args = ap.parse_args()

    all_rows = []
    for dim in args.dim:
        for n in args.clients:
            for d in args.dropout:
                for s in args.sparsity:
                    for label in args.baselines:
                        if label == "B1" and n > args.max_complete_n:
                            all_rows.append(skipped_row(label, n, d, s, dim,
                                                        f"skipped: N > --max-complete-n {args.max_complete_n}"))
                            print(f"skip  {label} n={n}: complete graph above --max-complete-n")
                            continue
                        try:
                            rows = one_setting(label, n, d, s, dim, args.repeats, args.corruption,
                                               args.noise_multiplier)
                        except Infeasible as exc:
                            all_rows.append(skipped_row(label, n, d, s, dim, f"infeasible: {exc}"))
                            print(f"skip  {label} n={n} drop={d:.0%}: infeasible")
                            continue
                        all_rows.extend(rows)
                        r = rows[-1]
                        status = "ok   " if r["ok"] else "ABORT"
                        print(f"{status} {label} d={dim} n={n:5d} k={r['degree']:4d} t={r['threshold']:4d} drop={d:.0%} "
                              f"sparsity={s:<5} client={np.mean([x['client_seconds_mean'] for x in rows]):7.3f}s "
                              f"server={np.mean([x['server_seconds'] for x in rows]):7.2f}s "
                              f"up/client={r['bytes_up_per_client'] / 1024:8.1f}KB err={r['max_abs_error']:.2e}")

    if all_rows:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
