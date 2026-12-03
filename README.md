# EdgeRobust-IDS

Code and results for *Compressed but Not Robust? Model Compression and Feasible Evasion in NetFlow-Based IoT Intrusion Detection* (Z. Arafat, M. Ronkin).

The study asks whether compressing an IoT flow detector (quantisation, pruning, distillation, smaller tree ensembles) changes its robustness to an attacker who can only inject packets into its own flow, with every NetFlow v2 field updated exactly.

## Layout

| Path | Content |
|---|---|
| `edgerobust/features.py` | NetFlow v2 loading, deduplication, encoding, stratified split |
| `edgerobust/constraints.py` | Forward packet-injection threat model: controls, exact update, feasibility checker, differentiable twin |
| `edgerobust/attacks.py` | Constrained white-box attack (CPGD, BPDA for quantised models), hard-label black-box attack, in-loop adversarial training |
| `edgerobust/models.py` | MLP training, distillation, pruning, simulated INT8/INT4/FP16 quantisation, QAT, operating-point offsets, cost metrics |
| `edgerobust/run_experiment.py` | One full experiment (33 detectors, all attacks, budgets, decision rules) per seed |
| `scripts/dedup_full.py` | Builds the deduplicated samples from the full NF-ToN-IoT-v2 / NF-CSE-CIC-IDS2018-v2 CSV files |
| `scripts/kaggle/` | Kaggle launchers for the three runs (`kaggle_run.py`, `kaggle_run_op.py`, `kaggle_run_cic.py`) |
| `tests/` | Tests of the threat model (feasibility, idempotent projection, twin vs exact update) |
| `results/kaggle/` | Per-seed results of all runs (JSON lines, one per detector, seed, budget and decision rule) |
| `analysis/analyze_all.py` | All statistics (paired Wilcoxon with Holm correction, Spearman), writes `results/analysis/all_*.csv` |
| `analysis/make_figures.py` | Figures 1 and 2 |
| `scripts/int8_ort.py` | Integer inference with ONNX Runtime (Section 5.5): size, latency, macro-F1, robustness and agreement with the simulated quantisation; results in `results/int8_ort.json` |

## Reproducing

```bash
pip install -r requirements.txt   # plus onnx and onnxruntime for scripts/int8_ort.py
pytest -q tests                               # threat-model tests (needs data/nf_ton_iot_v2_unique.csv.gz)
python scripts/dedup_full.py NF-ToN-IoT-v2.csv data/nf_ton_iot_v2_unique.csv.gz --order sorted
python scripts/dedup_full.py NF-CSE-CIC-IDS2018-v2.csv data/nf_cse_cic_ids2018_v2_unique.csv.gz --order appearance
python -m edgerobust.run_experiment --data data/nf_ton_iot_v2_unique.csv.gz --seeds 0 1 2 3 4 --out results/kaggle/main.jsonl
python analysis/analyze_all.py .
python analysis/make_figures.py .
```

The datasets are available from their authors (University of Queensland NIDS datasets, https://staff.itee.uq.edu.au/marius/NIDS_datasets/, NetFlow V2 section); they are not redistributed here. The two commands above rebuild the paper's samples exactly (verified row by row: 309,995 and 270,299 flows). Everything in `analysis/` runs from the stored results in `results/` without the datasets.

| Paper item | Produced by |
|---|---|
| Table 1 (duplicates) | `scripts/dedup_full.py` (printed counts) |
| Table 2 (identities) | `tests/test_constraints.py`, `edgerobust/constraints.check` |
| Table 3 (the 33 detectors) | `edgerobust/run_experiment.py` (model list) and `edgerobust/models.py` (compression operators) |
| Table 4, Section 5 statistics | `analysis/analyze_all.py` → `results/analysis/all_summary.csv`, `all_parent.csv`, `all_contrasts.csv` |
| Table 5 (ONNX Runtime integer inference) | `scripts/int8_ort.py data/nf_ton_iot_v2_unique.csv.gz results/int8_ort.json 0,1,2` |
| Fig. 1, Fig. 2 | `analysis/make_figures.py` |

Note: in the reported runs, the FP16 models at the NF-ToN-IoT-v2 operating points on seed 2 produced undefined thresholds (half-precision overflow on an out-of-range validation flow); `analyze_all.py` excludes those eight rows. The code now sets thresholds from finite scores only (`models.safe_quantile`) and offers input clipping (`Encoder(clip_z=...)`).
