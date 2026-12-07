# erasure-ready-unlearning

Class-aware sharded architecture for class-level machine unlearning: code, experiments and paper
(IEEE SysCon 2027 submission). Paper source and compiled PDF: [`paper/main.pdf`](paper/main.pdf).

## What this is
A deep-learning service that must honour class-deletion requests ("forget every sample of class c", GDPR Art. 17-style)
under accuracy, latency, cost and storage constraints. This repo compares data-placement designs (random SISA shards,
class-aware sequential slices with replay and a gate, one model per class as in ARCANE) using system-level metrics:
time-to-compliance, retraining cost, storage, inference cost, availability, and a verification procedure for erasure.

Architecture (Fig. 1 of the paper): a deletion controller turns `del(c)` into a placement plan without `c`; the system
is rebuilt through a **lineage-keyed component store** (`src/system.py`), so every component whose training lineage
excludes `c` is reused and every other one (affected specialists and the gate) is retrained without `c`. Deleting a
class and training from scratch on the remaining data are the same rebuild, which makes exactness testable
(`src/exactness_proof.py`, `src/scratch_ref.py`, `src/mps_weight_check.py`).

Systems under test (same ResNet-20 trunk, 45k/5k/10k split of CIFAR-10, seeds 0–2):

| ID | System | Code |
|---|---|---|
| S0 | monolithic model, retrained from scratch without `c` (gold standard) | `src/run_s0.py` |
| S1 | SISA, random placement, mean-softmax aggregation | `src/sisa_random.py` |
| S2 | ours without a learned router (read from the S3 runs) | `src/summarize.py` |
| S3 | ours: class-aware sequential slices + replay + gate retrained on every deletion | `src/run_s3.py` |
| S4 | as S3 but the gate is never retrained (approximate) | `src/run_s3.py --retrain-gate 0` |
| S5 | ARCANE-style: one one-class model per class (reimplementation) | `src/arcane.py` |
| S6 | approximate baseline: fine-tune S0 on the retain data | `src/s6_finetune.py` |

## Attribution
This repository builds on the original thesis code at https://github.com/SiamFS/sisa-class-unlearning
(Siam Ferdous et al.), reused with permission. The ResNet-20 backbone, recipe and gate retraining follow Siam Ferdous's
`resnet-backbone` branch of that repository; the core here is a reimplementation around a lineage-keyed store.

Paper (preprint of the earlier version): *Machine Unlearning for Class Removal through SISA-based Deep Neural Network
Architectures*, arXiv:2604.27804 — https://arxiv.org/abs/2604.27804

Authors: Ishrak Hamim Mahi, Siam Ferdous, Md Sakib Sadman Badhon, Nabid Hasan Omi, Md Habibun Nabi Hemel,
Farig Yousuf Sadeque, Md. Tanzim Reza.

## Setup (Apple silicon)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
mkdir -p data && cd data
curl -O https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz && tar xzf cifar-10-python.tar.gz
curl -O https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz && tar xzf cifar-100-python.tar.gz   # generality check only
cd ..
```
PyTorch uses the MPS backend on Apple silicon; on NVIDIA machines install the matching CUDA build of torch instead.
`ERASE_DEVICE=cpu` forces the CPU (used for the deterministic exactness proof); `ERASE_DATASET=cifar100c` switches to
CIFAR-100 with its 20 superclasses as labels.

## Hardware and runtimes
All results were measured on one MacBook Pro, Apple M5 Pro (15 cores, 24 GB), macOS 27.2, Python 3.12.15,
PyTorch 2.15.0 (MPS); details in [`results/hardware.md`](results/hardware.md). Measured wall-clock per seed
(10 CIFAR-10 class deletions, including the original training): S0 ~1.7 h, S1 ~1.8 h, S3 ~1.2 h, S5 ~8 min,
S6 ~8 min; on CIFAR-100 superclasses (20 deletions) S0 and S3 ~4 h each.
Each experiment writes one JSON file per (system, configuration, deleted class, seed) to `results/raw/` and skips work
whose result file already exists, so runs can be interrupted and resumed.

## Reproducing the paper
Every number in the paper is a LaTeX macro written by `src/make_tables.py` from `results/raw/*.json`; nothing is typed
by hand. The raw results are committed, so tables and figures can be regenerated without any training:
```bash
.venv/bin/python -m src.make_tables   # runs src.summarize first; writes paper/generated/macros.tex and paper/tables/*.tex
.venv/bin/python -m src.plots         # writes figs/*.pdf
cd paper && tectonic main.tex         # compiles paper/main.pdf
```

Experiments behind each table and figure (one command per seed; `--seed 0|1|2`):

| Paper element | Commands |
|---|---|
| Table I (requirements) | pre-registered thresholds, [`results/requirements.md`](results/requirements.md) |
| Table II (main comparison) | `python -m src.run_s0 --seed 0`; `python -m src.run_s3 --seed 0`; `python -m src.run_s3 --seed 0 --retrain-gate 0`; `python -m src.sisa_random --seed 0`; `python -m src.arcane --seed 0`; `python -m src.s6_finetune --seed 0`; inference and storage: `python -m src.bench_inference`; FLOPs: `ERASE_DEVICE=cpu python -m src.bench_flops` |
| Table III (replay cap, slice order) | `python -m src.run_s3 --seed 0 --replay-cap 0.5` (also `0.3`, `0.0`); `python -m src.run_s3 --seed 0 --slice-order by_deletion_likelihood` |
| Fig. 5 (Pareto front) | design space: `python -m src.run_s3 --seed 0 --shards 3` (also `5`); `--placement balanced`; `--patience 3`; `python -m src.sisa_random --seed 0 --shards 5`; stopped monolith: `python -m src.s0_budget --seed 0` and `--budgets 1,2,3,4`; `python -m src.run_s0 --seed 0 --patience 3` |
| Fig. 3 (original-system audit), Fig. 4 (TTC per class) | `python -m src.plots` from the reproduction and main-comparison runs above (Fig. 2 is a TikZ diagram) |
| Table IV (traceability) | derived from the runs above by `src.make_tables` |
| Exactness (Sec. VI-B) | CPU, reduced scale: `ERASE_DEVICE=cpu python -m src.exactness_proof`; GPU, full scale: `python -m src.scratch_ref --seed 0 --cls 5 --rep 0` (all classes), then `python -m src.mps_weight_check` |
| Sequential requests | `python -m src.run_sequential --system S3 --seed 0 --order 0` (orders 0–2; also `--system S5`); stopped monolith on the same sequences: `python -m src.s0_budget_seq --seed 0` |
| Request streams | `python -m src.workload --seed 0` (model-based, from measured costs) |
| Availability during a deletion | `python -m src.availability --seed 0` |
| CIFAR-100 superclasses | `ERASE_DATASET=cifar100c python -m src.run_s3 --seed 0`; same for `src.run_s0` and `src.s0_budget` |
| Robustness and alternatives (Sec. VI-F) | scale: `python -m src.run_s3 --seed 0 --width 4`, `python -m src.scale_s0 --seed 0 --width 4`; adversarial grouping: `python -m src.run_s3 --seed 0 --placement pairsplit`; per-class variants: `python -m src.arcane --seed 0 --variant nobn` (also `rot`); untrained routers: `python -m src.routing_alt --seed 0`; frozen pretrained backbone: `python -m src.frozen_features --seed 0`; noisy fine-tuning: `python -m src.s6_noisy --seed 0`; model cost: `python -m src.model_cost` |
| Residual audit (Sec. V-C, VI-F) | `python -m src.audit_oracle --seed 0`; `python -m src.audit_residual --seed 0` (also `--width 4`); `python -m src.audit_extra --seed 0`; `python -m src.audit_ruler --seed 0`; then `python -m src.audit_lira` and `python -m src.audit_summary` (CPU, pooled over seeds) |
| Reproduction of the original paper | `bash scripts/p1a_repro.sh 2 5 dog` (original code at commit f8b5c9f, needs a worktree of the original repo); `python -m src.p1a_collect 2 5 dog`; baseline retrain: `python -m src.p1a_model1 dog`; `python -m src.p1a_gate_audit 2 5 dog`; `python -m src.p1a_aggregation 2 5 dog`; `python -m src.p1a_table` |

Prefix every command with `.venv/bin/`. To run a campaign unattended, put one command per line in
`results/queue.txt` and start `python -m src.run_queue`; it runs them top to bottom, one job at a time, and records
finished commands in `results/queue_done.txt`. Creating `results/PAUSE` stops it (and any running job) at the next
epoch; jobs resume from their checkpoints.

## Repository layout
- `src/common.py` — data and splits, models, training with early stopping, experiment ids, result files, timing.
- `src/system.py` — placement policies, slice trainers with replay, gate, lineage-keyed store, deletion = rebuild.
- `src/run_s0.py`, `src/sisa_random.py`, `src/run_s3.py`, `src/arcane.py`, `src/s6_finetune.py` — systems S0–S6;
  `src/run_sequential.py`, `src/s0_budget*.py`, `src/workload.py`, `src/availability.py` — request sequences, stopped
  retraining, request streams, degraded serving.
- `src/exactness_proof.py`, `src/scratch_ref.py`, `src/mps_weight_check.py` — exactness tests;
  `src/audit_*.py` — residual audit (membership inference, few-shot relearning, CKA, RULER).
- `src/routing_alt.py`, `src/frozen_features.py`, `src/s6_noisy.py`, `src/scale_s0.py` — design alternatives and
  robustness checks; `src/bench_*.py`, `src/model_cost.py` — inference, storage, FLOPs and throughput.
- `src/p1a_*.py`, `scripts/p1a_repro.sh` — reproduction and audit of the original system (arXiv:2604.27804).
- `src/summarize.py`, `src/make_tables.py`, `src/plots.py` — metrics (retain/forget accuracy, agreement with S0,
  MIA AUC, lineage audit), the paper's number macros and tables, figures; `src/abstract_text.py` — plain-text
  abstract (`paper/abstract_plain.txt`); `src/flatten_paper.py` — regenerates `paper_elements/`.
- `results/raw/` — one JSON per experiment; `results/*.md` — reproduction report, requirements, decision record,
  findings, audits; `figs/` — figures; `paper/` — LaTeX source and PDF.
- `paper_elements/` — editable single-file copy of the paper (`main.tex` + figures as PDF/SVG/PNG + standalone
  figure script); see its README.
- `docs/explainer_bn/` — plain-language Bangla explainer of the original and the revised work (PDF; `build.py`
  writes the HTML, printed to PDF with headless Chrome).

## License
MIT — see [LICENSE](LICENSE).

## How to cite
See [CITATION.cff](CITATION.cff).
