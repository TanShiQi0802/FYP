# Vanguard-FL

Privacy-preserving federated learning with secure multi-party computation (CCDS26-0037).

## Layout

| Folder | Contents |
|---|---|
| `vanguard_fl/` | the protocol: crypto, topology, masking, dropout recovery, distributed DP (`privacy.py`), MNIST training |
| `comparison/` | baselines B0-B5, the torch-free training engine, attacks and abort-rate analysis |
| `experiments/` | scripts that write CSVs to `experiments/results/` |
| `tests/` | 93 tests; run without torch or pytest |
| `docs/` | methodology and the report (LaTeX source and `main.pdf`) |

## Run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python tests\run_tests.py
python experiments\compare_security.py
python experiments\compare_cost.py
python experiments\clip_convergence.py
python experiments\compare_accuracy.py --clients 20 --rounds 2 --epsilon 8
python experiments\compare_accuracy.py
python experiments\train_mnist.py --clients 100 --rounds 20 --target-epsilon 8 --clip-strategy fixed
```

## Experiments

| Script | Output | Measures |
|---|---|---|
| `protocol_benchmark.py` | `protocol_benchmark.csv` | Vanguard-FL cost alone |
| `compare_cost.py` | `compare_cost.csv` | time per client and server time, bytes, quantisation step and noise for B0-B5 over N, dropout, sparsity and model size `--dim` |
| `make_figures.py` | `figures/*.png`, `figures/tables/*` | report figures and tables (CSV, LaTeX, Markdown) from the CSVs in `--results` |
| `compare_security.py` | `compare_security_params.csv` | (k, t) and exposure under the mean and tail rules; feasibility map |
| | `compare_security_abort.csv` | abort rate vs dropout, with and without the cohort check |
| | `compare_security_attacks.csv` | isolation, chosen beacon, low threshold, lowered cohort against every baseline |
| | `compare_security_differencing.csv` | cross-round differencing attack with and without DP noise |
| `clip_convergence.py` | `clip_convergence.csv` | quantile clipper with exact vs noised indicator |
| `compare_accuracy.py` | `compare_accuracy_rounds.csv`, `_summary.csv`, `_args.json` | accuracy per round; accuracy vs epsilon for B4 and B5 |
| `train_mnist.py` | `mnist_*.csv` | one Vanguard-FL run, optionally with DP |

## Baselines

| Label | Configuration |
|---|---|
| B0 | Plain FedAvg, no masking |
| B1 | Bonawitz 2017: complete graph, majority threshold |
| B2 | Bell 2020 style: O(log N) graph, mean rule `t > gamma k`, server beacon, no admission control |
| B3 | Vanguard-FL without DP |
| B4 | Vanguard-FL with distributed Skellam noise |
| B5 | Local Gaussian DP at matched epsilon, no secure aggregation |

## Methodology

The protocol, privacy accounting and evaluation design are specified in [`docs/methodology.md`](docs/methodology.md).
