# Paired-DocRE

Official code, frozen audit manifests, fold assignments, inclusion probabilities, and evaluation scripts for:

> **Paired document audits for document-level relation extraction under systematic label omission**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Large-scale document-level relation extraction (DocRE) datasets suffer from pervasive false negatives—for example, across 2,924 aligned training documents, DocRED records only **37.3%** of Re-DocRED's cross-sentence facts. Re-annotating an entire corpus is expensive, while fine-tuning solely on a small revised subset discards ~90–96% of training documents during adaptation.

**Paired Document Audits** reuse a small probability-sampled subset of paired original/revised documents (5% or 10% budget, including 29 paid development documents) for two complementary tasks:

1. **Paired Soft-ATGL (Training):** Each audited document supervises the student with inverse-probability weighting (IPW) and trains cross-fitted fold teachers that supply calibrated continuous soft targets for the remaining unaudited documents—preserving the exact expected adaptive-threshold global loss (ATGL) under arbitrary label dependence.
2. **DR-HT (Corpus Auditing):** On independent probability-sampled audits of a fixed predictor, doubly robust Horvitz–Thompson estimation reduces corpus Brier risk estimation RMSE by **28.9%** (5% budget) and **33.0%** (10% budget) relative to standard Horvitz–Thompson estimation.

<p align="center">
  <img src="assets/fig1_motivation.png" alt="Cross-sentence label omission and paired document audit motivation" width="62%">
</p>
<p align="center"><em>Figure 1: Cross-sentence label omission in DocRED vs. paired revision in Re-DocRED.</em></p>

<p align="center">
  <img src="assets/fig2_method.png" alt="Paired Soft-ATGL training and inference pipeline" width="94%">
</p>
<p align="center"><em>Figure 2: Overview of Paired Document Audits — (a) cross-fitted fold teachers and dual-stream IPW + soft-target student training; (b) adaptive-threshold inference.</em></p>

---

## Key Results

### 1. Re-DocRED Test Micro-F1 (Zero Offset)

| Backbone | Budget (train + dev) | Method | Micro-F1 | Ign-F1 | LT-50 | Added-Fact Recall |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **RoBERTa-large** *(5 draws)* | 5% (117 + 29) | Hard-ATGL ($\alpha=16.5$) | 68.96 ± 1.05 | — | — | 50.87 |
| **RoBERTa-large** *(5 draws)* | 5% (117 + 29) | Paired Soft-BCE ($w_+=1$) | 72.48 ± 0.41 | — | — | 56.23 |
| **RoBERTa-large** *(5 draws)* | 5% (117 + 29) | **Paired Soft-ATGL ($\alpha=8.0$, Ours)** | **74.05 ± 0.52** | — | — | **68.48** |
| **RoBERTa-large** *(2 seeds)* | 10% (263 + 29) | ATLoss fine-tuning | 72.04 ± 0.72 | 71.63 | 54.27 | 54.92 |
| **RoBERTa-large** *(2 seeds)* | 10% (263 + 29) | Hard-ATGL ($\alpha=16.5$) | 73.98 ± 0.72 | 73.40 | 56.94 | 61.85 |
| **RoBERTa-large** *(2 seeds)* | 10% (263 + 29) | **Paired Soft-ATGL ($\alpha=8.0$, Ours)** | **75.78 ± 0.17** | **74.89** | **63.11** | **72.87** |
| **BERT-base (30ep cased)** | 10% (263 + 29) | Hard-ATGL ($\alpha=12$, paid-dev ES) | 65.84 ± 0.07 | 65.16 | 45.83 | 51.05 |
| **BERT-base (30ep cased)** | 10% (263 + 29) | Paired Hard-Pseudo-ATGL ($\alpha=12, \tau=0.5$) | 66.48 ± 0.08 | 66.04 | 48.50 | 47.33 |
| **BERT-base (30ep cased)** | 10% (263 + 29) | **Paired Soft-ATGL ($\alpha=12$, Ours)** | **69.76 ± 0.04** | **69.05** | **54.65** | **57.15** |
| **BERT-base (30ep cased)** | 10% (263 + 29) | **Paired Soft-ATGL ($\alpha=16.5$, Ours)** | **70.19 ± 0.09** | **69.37** | **55.55** | **60.51** |

- **5-draw gain:** Across five independent 5% audit draws on RoBERTa-large, Paired Soft-ATGL improves default micro-F1 by **+5.08 points** (`[4.44, 5.75]`) over Hard-ATGL and increases added-fact recall from **50.87%** to **68.48%**.
- **Soft vs. hard pseudo-labels:** Holding the five-fold teachers, initialization, $\alpha=12$, and update budget fixed on 30-epoch cased BERT-base, retaining continuous soft probabilities beats binarized hard pseudo-labels ($\tau=0.5$) by **+3.27 F1** (`[2.80, 3.76]`).
- **Acceptance-rule trade-off:** Under a strict development precision floor (matching Hard-ATGL's default dev precision), unweighted **Paired Soft-BCE** achieves higher average precision (**81.17 vs. 78.98**) and outperforms Paired Soft-ATGL on all five draws (**71.06 vs. 69.49**).

<p align="center">
  <img src="assets/fig3_draw_tradeoff.png" alt="Five-draw Paired Soft-ATGL vs Hard-ATGL trade-off at 5% budget" width="90%">
</p>
<p align="center"><em>Figure 3: Paired Soft-ATGL vs. Hard-ATGL across five independent 5% audit draws on Re-DocRED (RoBERTa-large, zero offset).</em></p>

### 2. Doubly Robust Corpus Auditing (DR-HT)

<p align="center">
  <img src="assets/fig4_active_audit.png" alt="DR-HT corpus risk estimation bias and RMSE under uniform and active stratified auditing" width="90%">
</p>
<p align="center"><em>Figure 4: Bias and RMSE of unadjusted, Horvitz–Thompson (HT), and doubly robust HT (DR-HT) corpus risk estimators under uniform and active stratified sampling.</em></p>

---

## Repository Structure

```text
Paired-DocRE/
├── assets/                   # Paper figures rendered for documentation
├── src/                      # Core PyTorch implementation
│   ├── data.py               # Paired corpus alignment, fold indexing, and audit splits
│   ├── model.py              # ATLOP localized context pooling encoder (BERT / RoBERTa)
│   ├── losses.py             # Paired Soft-ATGL, Soft-BCE, Hard-ATGL, nnDR-ATGL, ATLoss
│   ├── imputer.py            # Cross-fitted OOF teacher calibration & soft-target estimation
│   ├── train.py              # Dual-stream IPW + soft-target training loop
│   ├── active_audit.py       # Stratified active sampling & HT / DR-HT estimators
│   ├── metrics.py            # F1, Ign-F1, LT-50, RevR, AUPRC, Brier, paired bootstrap
│   └── baselines/            # ATGL, P3M, and self-training (CAST / LogicST) components
├── scripts/                  # Data prep, training, ablation, and evaluation entry points
│   ├── prepare.py            # DocRED + Re-DocRED alignment, deduplication & audit manifests
│   ├── prepare_external.py   # DWIE & HacRED synthetic omission masks & audit splits
│   ├── run.py                # End-to-end training & evaluation CLI (RoBERTa / BERT)
│   ├── run_bert_30ep.py      # 30-epoch cased BERT-base paired-audit suite
│   ├── run_hard_pseudo_control.py  # Same-teacher Hard-Pseudo-ATGL vs. Soft-ATGL control
│   ├── run_external.py       # DWIE & HacRED external validation runner
│   ├── run_active_audit_sim_v2.py  # Finite-population DR-HT & active audit simulation
│   └── ...                   # Threshold sweep, sealed-test scoring & aggregation scripts
├── manifests/                # Frozen audit manifests, fold assignments & inclusion probabilities
│   ├── kbs_controls_plan.json
│   ├── redocred/             # Dataset SHA-256 manifest, 5-fold splits & 5%/10% audit draws
│   └── active_audit/         # Active-HT & deterministic baseline inclusion probabilities
└── tests/                    # Fast CPU unit & regression test suite
```

---

## Quickstart

### 1. Environment

```bash
conda create -n paired-docre python=3.11 -y
conda activate paired-docre
pip install -r requirements.txt
```

### 2. Datasets

We do not redistribute third-party corpora. Download the official releases from their public repositories:

- **DocRED:** <https://github.com/thunlp/DocRED>
- **Re-DocRED:** <https://github.com/tonytan48/Re-DocRED>
- **Re²-DocRED:** <https://github.com/klassessg/re2-docred>
- **DWIE:** <https://github.com/klimzaporojets/DWIE> (article texts via <https://huggingface.co/datasets/DFKI-SLT/DWIE>)
- **HacRED:** <https://github.com/qiaojiim/HacRED>

Place raw DocRED and Re-DocRED files under `data/raw/{docred,redocred,meta}` and build the deduplicated paired pool and audit manifests (exact frozen manifests are also provided in `manifests/redocred/`):

```bash
PYTHONPATH=. python scripts/prepare.py --raw-dir data/raw --output-dir data/processed
```

### 3. Training & Evaluation

**RoBERTa-large / BERT-base Paired Soft-ATGL pipeline (`scripts/run.py`):**

```bash
# Step 0: Warm-start ATLOP on original (unrevised) training labels
PYTHONPATH=. python scripts/run.py train \
  --variant atlop_orig \
  --data-dir data/processed \
  --model-name-or-path roberta-large \
  --dev-track audit_split_dev \
  --seed 1337 \
  --output-dir runs/roberta_b05_s1337/atlop_orig

# Step 1: Train 5-fold cross-fitted audit teachers (5% budget, seed 1337)
PYTHONPATH=. python scripts/run.py train-audit-teachers \
  --data-dir data/processed \
  --model-name-or-path roberta-large \
  --init-checkpoint runs/roberta_b05_s1337/atlop_orig/warm_start.pt \
  --dev-track audit_split_dev \
  --budget 0.05 --seed 1337 --audit-seed 1337 \
  --output-dir runs/roberta_b05_s1337/teachers

# Step 2: Train Paired Soft-ATGL student (alpha=8.0; use soft_bce_paired for Soft-BCE)
PYTHONPATH=. python scripts/run.py train \
  --variant soft_atgl_paired \
  --data-dir data/processed \
  --model-name-or-path roberta-large \
  --init-checkpoint runs/roberta_b05_s1337/atlop_orig/warm_start.pt \
  --imputer-dir runs/roberta_b05_s1337/teachers \
  --dev-track audit_split_dev \
  --budget 0.05 --seed 1337 --audit-seed 1337 \
  --atgl-alpha 8.0 \
  --output-dir runs/roberta_b05_s1337/soft_atgl_paired

# Step 3: Score checkpoint on the sealed test split
PYTHONPATH=. python scripts/run.py eval \
  --checkpoint runs/roberta_b05_s1337/soft_atgl_paired/best.pt \
  --data-dir data/processed --eval-split test_sealed --dev-track audit_split_dev \
  --output-dir runs/roberta_b05_s1337/eval_soft_atgl
```

**30-epoch cased BERT-base suite & matched-teacher Hard-Pseudo-ATGL ablation:**

```bash
PYTHONPATH=. python scripts/run_bert_30ep.py --mode full_suite --model-name-or-path bert-base-cased
PYTHONPATH=. python scripts/run_hard_pseudo_control.py --model-name-or-path bert-base-cased
```

**DR-HT & active stratified auditing simulation (CPU-only):**

```bash
PYTHONPATH=. python scripts/run_active_audit_sim_v2.py --output-dir runs/active_audit_sim
```

### 4. Unit Tests

Run the CPU test suite (loss identities, official Re-DocRED `Ign-F1` equivalence, finite-population HT/DR-HT unbiasedness, zero-leakage fold isolation, and external omission masks):

```bash
PYTHONPATH=. pytest tests/ -v
```

---

## Citation

If you find this repository useful, please cite:

```bibtex
@article{paired_docre_2026,
  title   = {Paired document audits for document-level relation extraction under systematic label omission},
  author  = {Authors},
  journal = {Knowledge-Based Systems (Under Review)},
  year    = {2026},
  url     = {https://github.com/EdvinCecilia/Paired-DocRE}
}
```

## License

This codebase is released under the [MIT License](LICENSE). Third-party benchmark datasets remain subject to their respective licenses.
