from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vanguard_fl.config import recommend_parameters
from vanguard_fl.protocol.beacon import ExternalBeacon, randk_seed
from vanguard_fl.protocol.client import Client
from vanguard_fl.protocol.quantize import Quantizer, clip_l2
from vanguard_fl.protocol.round import SecureAggregationRound
from vanguard_fl.protocol.server import Server
from vanguard_fl.protocol.sparsify import plan

MODEL_DIM = 18_378


def one_setting(n, dropout, sparsity, dim, repeats, corruption, seed=0,
                failure_prob=1e-6):
    k, t = recommend_parameters(n, dropout, corruption_fraction=corruption,
                                failure_prob=failure_prob)
    rows = []
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        source = ExternalBeacon(
            lambda r, s=rep: hashlib.sha256(
                b"bench-beacon|" + int(r).to_bytes(8, "big")
                + int(s).to_bytes(8, "big")).digest())
        server = Server(k, t, beacon_source=source)
        clients = [Client(i, server.signing.public_bytes, beacon_source=source)
                   for i in range(n)]
        grads = {i: rng.normal(0, 0.02, dim) for i in range(n)}
        q = Quantizer(clip=1.0, n_clients=n)
        driver = SecureAggregationRound(server, clients, sparsity)
        weights = rng.normal(0, 1, dim).astype(np.float32)
        dropped = set(rng.permutation(n)[:int(round(n * dropout))].tolist())

        t0 = time.perf_counter()
        res = driver.run(1, weights, lambda i: grads[i], q, 1.0,
                         drop_before_payload=dropped)
        wall = time.perf_counter() - t0

        err = float("nan")
        if res.ok:
            idx, _ = plan(dim, sparsity, randk_seed(server.setup.beacon, 1), 1)
            want = sum(clip_l2(grads[i], 1.0)[0][idx]
                       for i in range(n) if i not in dropped)
            err = float(np.abs(res.aggregate - want).max())

        rows.append({
            "n_clients": n, "degree": k, "threshold": t, "dropout": dropout,
            "sparsity": sparsity, "dim": dim, "rep": rep,
            "ok": res.ok, "reason": res.reason, "n_included": res.n_included,
            "max_abs_error": err, "wall_seconds": wall,
            "client_seconds_mean": res.stats.get("client_seconds_mean", float("nan")),
            "client_seconds_max": res.stats.get("client_seconds_max", float("nan")),
            "server_seconds": res.stats.get("server_seconds", float("nan")),
            "setup_seconds": res.stats.get("phase1_setup", float("nan")),
            "integrity_seconds": res.stats.get("phase4_integrity", float("nan")),
            "reconstruct_seconds": res.stats.get("phase4_reconstruct", float("nan")),
            "bytes_up": res.stats.get("bytes_up", float("nan")),
            "bytes_down": res.stats.get("bytes_down", float("nan")),
            "bytes_up_per_client": res.stats.get("bytes_up", float("nan")) / n,
            "bytes_down_per_client": res.stats.get("bytes_down", float("nan")) / n,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--dropout", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    ap.add_argument("--sparsity", type=float, nargs="+", default=[1.0, 0.25])
    ap.add_argument("--dim", type=int, default=MODEL_DIM)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--corruption", type=float, default=0.2,
                    help="fraction of neighbours assumed corrupt (privacy floor)")
    ap.add_argument("--out", default="experiments/results/protocol_benchmark.csv")
    args = ap.parse_args()

    all_rows = []
    for n in args.clients:
        for d in args.dropout:
            for s in args.sparsity:
                try:
                    rows = one_setting(n, d, s, args.dim, args.repeats, args.corruption)
                except ValueError as exc:
                    print(f"n={n} dropout={d}: skipped ({exc})")
                    continue
                all_rows.extend(rows)
                r = rows[-1]
                status = "ok " if r["ok"] else "ABORT"
                print(f"{status} n={n:5d} k={r['degree']:3d} t={r['threshold']:3d} "
                      f"drop={d:.0%} sparsity={s:<5} "
                      f"client={np.mean([x['client_seconds_mean'] for x in rows]):7.3f}s "
                      f"server={np.mean([x['server_seconds'] for x in rows]):7.2f}s "
                      f"up/client={r['bytes_up_per_client']/1024:8.1f}KB "
                      f"err={r['max_abs_error']:.2e}")

    if all_rows:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
