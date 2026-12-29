from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

B0_STYLE = dict(ls="--", mfc="none", mew=1.5, zorder=5)
B4_STYLE = dict(ls="--", mfc="none", mew=1.5, zorder=5)
COLOURS = {"B0": "#7a7a7a", "B1": "#8e5bb5", "B2": "#e08a1e", "B3": "#1f6fb4", "B4": "#2a9d55", "B5": "#d1362f"}
NAMES = {"B0": "B0 plain FedAvg", "B1": "B1 complete graph", "B2": "B2 mean rule", "B3": "B3 Vanguard-FL",
         "B4": "B4 Vanguard-FL + DP", "B5": "B5 local DP"}
TAIL = 5


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def eps_key(r):
    e = r.get("target_epsilon", "")
    return "" if e in ("", None) else f"{float(e):g}"


class Accuracy:
    def __init__(self, results):
        self.runs = defaultdict(dict)
        for path in glob.glob(os.path.join(results, "compare_accuracy_rounds_*.csv")):
            tag = re.match(r"compare_accuracy_rounds_(.*)\.csv", os.path.basename(path)).group(1)
            curves = defaultdict(list)
            for r in read(path):
                curves[(r["baseline"], eps_key(r))].append((int(r["round_no"]), num(r["accuracy"])))
            for key, pts in curves.items():
                pts.sort()
                self.runs[tag][key] = np.array([a for _, a in pts], dtype=float)

    def seeds(self, tag):
        return [t for t in self.runs if t == tag or re.fullmatch(re.escape(tag) + r"_seed\d+", t)]

    def tail(self, tag, label, eps=""):
        vals = []
        for t in self.seeds(tag):
            curve = self.runs[t].get((label, eps))
            if curve is None:
                continue
            ok = curve[~np.isnan(curve)]
            if ok.size:
                vals.append(float(ok[-TAIL:].mean()))
        if not vals:
            return float("nan"), float("nan"), 0
        return float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0, len(vals)

    def curve(self, tag, label, eps=""):
        return self.runs.get(tag, {}).get((label, eps))


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def below(ax, ncol=2):
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=ncol, frameon=False)


def save(fig, out, name):
    if not fig.legends:
        fig.tight_layout()
    path = os.path.join(out, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def write_table(tables, name, header, rows, caption):
    with open(os.path.join(tables, name + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    tex = lambda c: str(c).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
    cols = "l" + "r" * (len(header) - 1)
    lines = ["\\begin{table}[h]", "\\centering", f"\\caption{{{tex(caption)}}}", "\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{{cols}}}",
             "\\hline", " & ".join(tex(h) for h in header) + " \\\\", "\\hline"]
    lines += [" & ".join(tex(c) for c in row) + " \\\\" for row in rows]
    lines += ["\\hline", "\\end{tabular}", "\\end{adjustbox}", f"\\label{{tab:{name}}}", "\\end{table}"]
    with open(os.path.join(tables, name + ".tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    md = ["**" + caption + "**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(md)


def fmt(mean, std, n):
    if np.isnan(mean):
        return "-"
    return f"{100 * mean:.1f} ± {100 * std:.1f}" if n > 1 else f"{100 * mean:.1f}"


def sweep(acc, out, tables, md, points, xlabel, fname, title, eps="4"):
    labels = [("B0", ""), ("B3", ""), ("B4", eps), ("B5", eps)]
    xs = np.arange(len(points))
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    rows = [[p[0]] for p in points]
    for b, e in labels:
        stats = [acc.tail(tag, b, e) for _, tag in points]
        m = np.array([s[0] for s in stats])
        sd = np.array([s[1] for s in stats])
        ax.errorbar(xs, 100 * m, yerr=100 * sd, marker="o", capsize=3, color=COLOURS[b],
                    label=NAMES[b] + (f" (ε={e})" if e else ""), **(B0_STYLE if b == "B0" else {}))
        for i, s in enumerate(stats):
            rows[i].append(fmt(*s))
    ax.set_xticks(xs, [p[0] for p in points])
    ax.set_ylim(0, 100)
    style(ax, xlabel, f"Test accuracy (%), mean of last {TAIL} rounds", title)
    below(ax)
    save(fig, out, fname + ".png")
    header = [xlabel, "B0", "B3", f"B4 (ε={eps})", f"B5 (ε={eps})"]
    md.append(write_table(tables, fname.replace("fig_", "table_"), header, rows, title))


def accuracy_figures(acc, out, tables, md):
    sweep(acc, out, tables, md, [("100", "n100"), ("500", "base"), ("1000", "n1000")],
          "Number of users N", "fig_accuracy_vs_users", "Accuracy against number of users (10% of coordinates sent)")
    sweep(acc, out, tables, md, [("10%", "base"), ("25%", "s025"), ("100%", "s1")],
          "Share of gradient coordinates sent", "fig_accuracy_vs_sparsity", "Accuracy against gradient coordinates sent (N = 500)")
    sweep(acc, out, tables, md, [("0%", "base"), ("10%", "d01"), ("30%", "d03")],
          "Share of users dropped", "fig_accuracy_vs_dropout", "Accuracy against dropped users (N = 500)")

    epsilons = ["1", "2", "4", "8"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    rows = [[e] for e in epsilons]
    for b in ("B4", "B5"):
        stats = [acc.tail("base", b, e) for e in epsilons]
        m = np.array([s[0] for s in stats])
        sd = np.array([s[1] for s in stats])
        ax.errorbar([float(e) for e in epsilons], 100 * m, yerr=100 * sd, marker="o", capsize=3,
                    color=COLOURS[b], label=NAMES[b])
        for i, s in enumerate(stats):
            rows[i].append(fmt(*s))
    for b in ("B0", "B3"):
        m, sd, n = acc.tail("base", b)
        if not np.isnan(m):
            ax.axhline(100 * m, color=COLOURS[b], ls="--" if b == "B0" else "-", lw=1.2,
                       zorder=5 if b == "B0" else 2, label=NAMES[b] + " (no DP)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_ylim(0, 100)
    style(ax, "Privacy budget ε (δ = 1e-5)", f"Test accuracy (%), mean of last {TAIL} rounds",
          "Accuracy against privacy budget (N = 500)")
    below(ax)
    save(fig, out, "fig_accuracy_vs_epsilon.png")
    md.append(write_table(tables, "table_accuracy_vs_epsilon", ["ε", "B4", "B5"], rows,
                          "Accuracy against privacy budget (N = 500, 60 rounds)"))

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for b, e, ls in [("B0", "", "--"), ("B3", "", "-"), ("B4", "8", "-"), ("B4", "4", "--"), ("B4", "2", ":"),
                     ("B5", "4", "-")]:
        c = acc.curve("base", b, e)
        if c is None:
            continue
        ax.plot(np.arange(1, len(c) + 1), 100 * c, color=COLOURS[b], ls=ls, zorder=5 if b == "B0" else 2,
                label=NAMES[b] + (f" ε={e}" if e else ""))
    ax.set_ylim(0, 100)
    style(ax, "Round", "Test accuracy (%)", "Accuracy over rounds (N = 500, 10% of coordinates sent)")
    below(ax, 3)
    save(fig, out, "fig_accuracy_curves.png")

    b0 = [("10%", "b0_s01_r100"), ("100%", "b0_s1_r100")]
    if any(acc.curve(t, "B0") is not None for _, t in b0):
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for (lab, t), ls in zip(b0, ["-", "--"]):
            c = acc.curve(t, "B0")
            if c is not None:
                ax.plot(np.arange(1, len(c) + 1), 100 * c, color=COLOURS["B0"], ls=ls, label=f"B0, {lab} sent")
        ax.axvline(60, color="k", lw=0.8, alpha=0.5)
        ax.set_ylim(0, 100)
        style(ax, "Round", "Test accuracy (%)", "Choosing the round budget (B0, N = 500)")
        ax.legend(fontsize=8, loc="lower right")
        save(fig, out, "fig_round_budget.png")


def cost_rows(results):
    rows = []
    for name in ("cost_grid.csv", "cost_b1.csv"):
        p = os.path.join(results, name)
        if os.path.exists(p):
            rows += [r for r in read(p) if r.get("ok") == "True" and r.get("client_seconds_mean")]
    return rows


def pick(rows, **kw):
    out = []
    for r in rows:
        if all(abs(num(r[k]) - v) < 1e-9 if isinstance(v, float) else r[k] == v for k, v in kw.items()):
            out.append(r)
    return out


def series(rows, label, xkey, ykey, scale=1.0, **kw):
    pts = {}
    for r in pick(rows, baseline=label, **kw):
        pts.setdefault(num(r[xkey]), []).append(num(r[ykey]) * scale)
    xs = sorted(pts)
    return xs, [float(np.mean(pts[x])) for x in xs]


def cost_figures(results, out, tables, md):
    rows = cost_rows(results)
    if rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        specs = [("client_seconds_mean", 1000, "Time per client (ms)"),
                 ("server_seconds", 1, "Server time (s)"),
                 ("bytes_up_per_client", 1 / 1024, "Upload per client (KB)")]
        for ax, (key, scale, ylab) in zip(axes, specs):
            for b in ("B0", "B1", "B2", "B3"):
                for d, ls in [(0.0, "-"), (0.1, "--"), (0.3, ":")]:
                    xs, ys = series(rows, b, "n_clients", key, scale, dropout=d, sparsity=0.1)
                    if xs:
                        ax.plot(xs, ys, marker="o", ms=4, ls=ls, color=COLOURS[b])
            style(ax, "Number of users N", ylab, ylab + " per round")
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=COLOURS[b], marker="o", label=NAMES[b]) for b in ("B0", "B1", "B2", "B3")]
        handles += [Line2D([], [], color="k", ls=ls, label=f"{d}% dropout") for d, ls in [(0, "-"), (10, "--"), (30, ":")]]
        fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        save(fig, out, "fig_cost_vs_users.png")

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, (key, scale, ylab) in zip(axes, specs):
            for b in ("B0", "B2", "B3"):
                xs, ys = series(rows, b, "dropout", key, scale, n_clients=1000.0, sparsity=0.1)
                if xs:
                    ax.plot([100 * x for x in xs], ys, marker="o", color=COLOURS[b], label=NAMES[b])
            style(ax, "Share of users dropped (%)", ylab, ylab + " (N = 1000)")
        axes[0].legend(fontsize=8)
        save(fig, out, "fig_cost_vs_dropout.png")

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for ax, (key, scale, ylab) in zip(axes, [specs[0], specs[2]]):
            for b in ("B0", "B2", "B3", "B4"):
                xs, ys = series(rows, b, "sparsity", key, scale, n_clients=500.0, dropout=0.1)
                if xs:
                    ax.plot([100 * x for x in xs], ys, marker="o", color=COLOURS[b], label=NAMES[b],
                            **(B4_STYLE if b == "B4" else {}))
            style(ax, "Share of coordinates sent (%)", ylab, ylab + " (N = 500, 10% dropout)")
        axes[1].legend(fontsize=8)
        save(fig, out, "fig_cost_vs_sparsity.png")

        trows = []
        for n in (100.0, 500.0, 1000.0):
            for d in (0.0, 0.1, 0.3):
                r3 = pick(rows, baseline="B3", n_clients=n, dropout=d, sparsity=0.1)
                r0 = pick(rows, baseline="B0", n_clients=n, dropout=d, sparsity=0.1)
                if not r3:
                    trows.append([int(n), f"{int(d * 100)}%", "infeasible", "-", "-", "-", "-"])
                    continue
                r3 = r3[0]
                trows.append([int(n), f"{int(d * 100)}%", f"{r3['degree']}/{r3['threshold']}",
                              f"{1000 * num(r3['client_seconds_mean']):.1f}", f"{num(r3['server_seconds']):.2f}",
                              f"{num(r3['bytes_up_per_client']) / 1024:.1f}",
                              f"{num(r0[0]['bytes_up_per_client']) / 1024:.1f}" if r0 else "-"])
        md.append(write_table(tables, "table_cost_users_dropout",
                              ["N", "Dropout", "k/t", "Client (ms)", "Server (s)", "Upload B3 (KB)", "Upload B0 (KB)"],
                              trows, "Vanguard-FL cost per round (10% of coordinates sent)"))

    p = os.path.join(results, "cost_dim.csv")
    if os.path.exists(p):
        drows = [r for r in read(p) if r.get("ok") == "True"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for ax, (key, scale, ylab) in zip(axes, [("client_seconds_mean", 1000, "Time per client (ms)"),
                                                 ("bytes_up_per_client", 1 / 1024, "Upload per client (KB)")]):
            for b in ("B0", "B2", "B3", "B4"):
                xs, ys = series(drows, b, "dim", key, scale)
                if xs:
                    ax.plot([x / 1000 for x in xs], ys, marker="o", color=COLOURS[b], label=NAMES[b],
                            **(B4_STYLE if b == "B4" else {}))
            style(ax, "Model size d (thousands of parameters)", ylab, ylab + " (N = 500, 10% dropout)")
        axes[0].legend(fontsize=8)
        save(fig, out, "fig_cost_vs_model_size.png")
        trows = []
        for d in sorted({int(num(r["dim"])) for r in drows}):
            r0 = pick(drows, baseline="B0", dim=float(d))
            r3 = pick(drows, baseline="B3", dim=float(d))
            if r0 and r3:
                trows.append([d, f"{1000 * num(r3[0]['client_seconds_mean']):.1f}", f"{num(r3[0]['server_seconds']):.2f}",
                              f"{num(r3[0]['bytes_up_per_client']) / 1024:.1f}",
                              f"{num(r0[0]['bytes_up_per_client']) / 1024:.1f}"])
        md.append(write_table(tables, "table_cost_model_size",
                              ["d", "Client (ms)", "Server (s)", "Upload B3 (KB)", "Upload B0 (KB)"], trows,
                              "Vanguard-FL cost against model size (N = 500, 10% dropout, all coordinates sent)"))


def security_figures(results, out, tables, md):
    p = os.path.join(results, "compare_security_abort.csv")
    if os.path.exists(p):
        rows = read(p)
        sizes = sorted({int(num(r["n_clients"])) for r in rows})
        fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 4.4), squeeze=False)
        for ax, n in zip(axes[0], sizes):
            design = ""
            for b in ("B1", "B2", "B3"):
                sel = [r for r in rows if r["baseline"] == b and r["admission_check"] == "True"
                       and int(num(r["n_clients"])) == n]
                pts = sorted((num(r["actual_dropout"]), num(r["abort_rate"])) for r in sel)
                if pts:
                    design = sel[0]["design_dropout"]
                    k, t = sel[0]["degree"], sel[0]["threshold"]
                    ax.plot([100 * x for x, _ in pts], [100 * y for _, y in pts], marker="o", ms=3,
                            color=COLOURS[b], label=f"{NAMES[b]} (k={k}, t={t})")
            style(ax, "Actual share of users dropped (%)", "Rounds aborted (%)",
                  f"Abort rate, N = {n} (designed for {int(100 * num(design))}% dropout)")
            below(ax, 1)
        save(fig, out, "fig_abort_rate.png")

    p = os.path.join(results, "compare_security_params.csv")
    if os.path.exists(p):
        rows = [r for r in read(p) if r.get("feasible") == "True" and r["exposure_prob"]]
        trows = [[r["baseline"], r["n_clients"], f"{int(100 * num(r['dropout']))}%", f"{r['degree']}/{r['threshold']}",
                  f"{num(r['exposure_prob']):.2e}", f"{num(r['expected_exposed_clients']):.2e}"] for r in rows]
        md.append(write_table(tables, "table_exposure",
                              ["Baseline", "N", "Dropout", "k/t", "P(coalition ≥ t)", "Expected exposed clients"],
                              trows, "Exposure to a 20% coalition under each parameter rule"))

    p = os.path.join(results, "compare_security_attacks.csv")
    if os.path.exists(p):
        rows = read(p)
        attacks = list(dict.fromkeys(r["attack"] for r in rows))
        labels = list(dict.fromkeys(r["baseline"] for r in rows))
        cell = {(r["attack"], r["baseline"]): r["outcome"] for r in rows}
        trows = [[a] + [cell.get((a, b), "-") for b in labels] for a in attacks]
        md.append(write_table(tables, "table_attacks", ["Attack"] + labels, trows,
                              "Outcome of malicious-server attacks"))

    p = os.path.join(results, "compare_security_differencing.csv")
    if os.path.exists(p):
        rows = read(p)
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        for b in dict.fromkeys(r["baseline"] for r in rows):
            pts = sorted((int(r["pairs"]), num(r["cosine"])) for r in rows if r["baseline"] == b)
            ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", ms=4 if b == "B0" else 3,
                    color=COLOURS.get(b, "k"), label=NAMES.get(b, b), **(B0_STYLE if b == "B0" else {}))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style(ax, "Pairs of rounds averaged", "Cosine with the victim's update", "Cross-round differencing attack (N = 50)")
        ax.legend(fontsize=8)
        save(fig, out, "fig_differencing.png")


def main() -> None:
    ap = argparse.ArgumentParser(description="Figures and tables for the report from the experiment CSVs.")
    ap.add_argument("--results", default="experiments/results")
    ap.add_argument("--out", default="experiments/figures")
    args = ap.parse_args()
    tables = os.path.join(args.out, "tables")
    os.makedirs(tables, exist_ok=True)
    md = []
    accuracy_figures(Accuracy(args.results), args.out, tables, md)
    cost_figures(args.results, args.out, tables, md)
    security_figures(args.results, args.out, tables, md)
    with open(os.path.join(tables, "all_tables.md"), "w") as fh:
        fh.write("\n\n".join(md) + "\n")
    print("wrote", os.path.join(tables, "all_tables.md"))


if __name__ == "__main__":
    main()
