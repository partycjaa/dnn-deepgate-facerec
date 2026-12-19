# DeepGate-FaceRec

**Open-set face verification with deep metric learning (PyTorch), plus a simulated 1:N access gate.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end face recognition pipeline that works on people the model has never seen in training. A pretrained ResNet-18 is fine-tuned with triplet loss so that every face becomes a 128-dimensional vector, and the distance between two vectors tells whether the photos show the same person. On top of this I built SmartGate, a simulated access gate that lets someone in only if their face is close enough to an enrolled staff member. Full write-up: [report](docs/report/report.pdf).

*Course project, Deep Neural Networks, MSc Machine Learning, University of Warsaw.*

## What I built

The whole pipeline, from raw data to a decision at the gate:

- Data analysis and splitting: explored the LFW dataset, filtered out identities that are too rare or too dominant, and split by identity so no person appears in more than one split.
- Identity-aware batch sampler (`src/data.py`): each batch holds P people with K photos each, so every batch contains same-person pairs and rare identities are not drowned out.
- Embedding network (`src/models.py`): pretrained ResNet-18, linear projection to 128 dimensions, L2 normalization.
- Triplet loss from scratch (`src/losses.py`): vectorised, written without `torch.nn.TripletMarginLoss`.
- Online triplet mining (`src/mining.py`): random, semi-hard and batch-hard strategies computed from the in-batch distance matrix, then compared against each other.
- Training (`src/trainer.py`): fine-tuning with separate learning rates for the backbone and the new head, checkpointing.
- Evaluation: ROC-AUC, EER and TAR@FAR using the metric utilities provided with the course template (`src/metrics.py`).
- SmartGate (`src/gate.py`): enrollment of staff templates, 1:N decisions and threshold sweeps showing the trade-off between security and convenience.

## What the experiments showed

Metric fine-tuning cut the verification error rate (EER) on unseen identities from about 34% to 8%, and batch-hard mining gave the best overall separation. The gate is a working prototype, not a finished product: 1:N identification turned out much harder than 1:1 verification. The report analyses why and lists next steps (angular-margin losses, several templates per person, multi-seed runs). Notebooks in `notebooks/` reproduce the analysis, training and gate demo.

## Engineering practices

- Reproducible environment with `uv` and a locked `uv.lock`.
- Linting and formatting with `ruff`, static typing with `mypy`, `pre-commit` hooks.
- Unit tests with `pytest`, run together with the code-quality checks in GitHub Actions CI.
- Type annotations and docstrings across `src/`.


## Author

Patrycja Maciejewska
