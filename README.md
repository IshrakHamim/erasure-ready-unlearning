# erasure-ready-unlearning

Class-aware sharded architecture for class-level machine unlearning: code, experiments and paper
(IEEE SysCon 2027 submission).

> Work in progress. Setup, commands per table/figure, hardware and expected runtimes are added as the experiments land.

## What this is
A deep-learning service that must honour class-deletion requests ("forget every sample of class c", GDPR Art. 17-style)
under accuracy, latency, cost and storage constraints. This repo compares data-placement designs (random SISA shards,
class-aware sequential slices with replay and a gate, one model per class as in ARCANE) using system-level metrics:
time-to-compliance, retraining cost, storage, inference cost, availability, and a verification procedure for erasure.

## Attribution
This repository builds on the original thesis code at https://github.com/SiamFS/sisa-class-unlearning
(Siam Ferdous et al.), reused with permission.

Paper (preprint): *Machine Unlearning for Class Removal through SISA-based Deep Neural Network Architectures*,
arXiv:2604.27804 — https://arxiv.org/abs/2604.27804

Authors: Ishrak Hamim Mahi, Siam Ferdous, Md Sakib Sadman Badhon, Nabid Hasan Omi, Md Habibun Nabi Hemel,
Farig Yousuf Sadeque, Md. Tanzim Reza.

## Setup (Apple silicon)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
```
PyTorch uses the MPS backend on Apple silicon; on NVIDIA machines install the matching CUDA build of torch instead.

## License
MIT — see [LICENSE](LICENSE).

## How to cite
See [CITATION.cff](CITATION.cff).
