# Paired-DocRE

Official code, frozen audit manifests, fold assignments, inclusion probabilities, and evaluation scripts for:

> **Paired document audits for document-level relation extraction under systematic label omission**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Across 2,924 aligned training documents, DocRED recorded only **37.3%** of Re-DocRED's cross-sentence facts. Revising an entire corpus is expensive. Fine-tuning only on the revised subset leaves approximately 90–96% of training documents unused during adaptation.

**Paired Document Audits** use probability samples of documents with both original and revised labels for two tasks.

1. **Paired Soft-ATGL training.** The student uses inverse-probability weighting (IPW) on audited documents. Fold teachers supply cross-fitted continuous soft targets for unaudited documents. With true conditional marginals, the soft loss equals the expected adaptive-threshold global loss (ATGL) under arbitrary label dependence.
2. **DR-HT corpus auditing.** In fold-uniform simulations with a fixed frequency predictor, doubly robust Horvitz–Thompson estimation reduced Brier-risk RMSE by **28.9%** at 5% and **33.0%** at 10% relative to standard Horvitz–Thompson estimation. Evaluated directly on four frozen RoBERTa-large Paired Soft-ATGL checkpoints over 500 unseen Re-DocRED test documents, neural+structural DR-HT reduced Brier-risk RMSE by **19.9%–23.9%** at 5% and **25.7%–28.6%** at 10% (versus −4.3% to +2.5% for structural covariates alone).

<p align="center">
  <img src="assets/fig1_motivation.png" alt="Cross-sentence label omission and paired document audit motivation" width="62%">
</p>
<p align="center"><em>Figure 1: Cross-sentence label omission in DocRED vs. paired revision in Re-DocRED.</em></p>

<p align="center">
  <img src="assets/fig2_method.png" alt="Paired Soft-ATGL training and inference pipeline" width="94%">
</p>
<p align="center"><em>Figure 2 shows (a) cross-fitted teachers and student training with IPW and soft targets and (b) adaptive-threshold inference.</em></p>

---

## Key Results

### 1. Re-DocRED Test Micro-F1 (Zero Offset)

| Backbone | Budget (train + dev) | Method | Micro-F1 | Ign-F1 | LT-50 | Added-Fact Recall |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **RoBERTa-large** *(2 seeds)* | 5% (117 + 29) | ATLoss fine-tuning | 69.32 ± 1.24 | 68.94 | 47.04 | 50.74 |
| **RoBERTa-large** *(2 seeds)* | 5% (117 + 29) | Hard-ATGL ($\alpha=16.5$, paid-selected) | 69.82 ± 1.02 | 69.39 | 47.82 | 52.67 |
| **RoBERTa-large** *(2 seeds)* | 5% (117 + 29) | **Paired Soft-ATGL ($\alpha=4.0$, paid-selected, Ours)** | **73.55 ± 0.02** | **72.96** | **57.23** | **60.69** |
| **RoBERTa-large** *(2 seeds)* | 5% (117 + 29) | **Paired Soft-ATGL ($\alpha=8.0$, transferred, Ours)** | **74.32 ± 0.22** | **73.43** | **60.72** | **69.51** |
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

**Paid-only vs. transferred weights at 5%.** In the original five-draw RoBERTa-large study, $\alpha=8$ (Paired Soft-ATGL) and $\alpha=16.5$ (Hard-ATGL) transferred from an archival 10-epoch lowercased BERT-base sweep on 499 public development documents outside the per-run budget. In our symmetric paid-only 5% RoBERTa-large grid ($\alpha\in\{4.0, 8.0, 16.5\}$, selecting strictly on the 29 paid development documents without accessing the 499-document public pool; Supplement S5.16, Table S26), both seeds independently selected $\alpha=16.5$ for Hard-ATGL and $\alpha=4.0$ for Paired Soft-ATGL (**73.55** test F1), gaining **+3.74** F1 points over Hard-ATGL (95% interval [3.24, 4.23]), **+4.23** over 5% ATLoss fine-tuning ([3.69, 4.79]), and remaining ahead under paid-dev max F1 (**+2.16** [1.75, 2.58]) and Hard-ATGL's paid-dev precision floor (**+0.89** [0.47, 1.31]; all $p_{\mathrm{boot}}<0.0002$).

- **Five-sample gain.** Across five 5% audit samples (four sharing the seed-1337 warm-start and optimization seed), Paired Soft-ATGL gained **5.08 micro-F1 points** over Hard-ATGL at zero offset (95% interval [4.44, 5.75]). Added-fact recall rose from **50.87%** to **68.48%**.
- **Matched $\lambda_g=0$ vs. $\lambda_g=1$ ablation across three acceptance rules.** Activating the unaudited soft term ($\lambda_g=1$) over the matched $\lambda_g=0$ control gained **+8.50** F1 points ([7.58, 9.44]) at zero offset, **+0.98** ([0.62, 1.35], $p_{\mathrm{boot}}<0.0002$) under paid-dev max F1, and **+0.51** ([0.07, 0.96], $p_{\mathrm{boot}}=0.0216$) under Hard-ATGL's paid-dev precision floor.
- **Soft vs. hard pseudo-labels.** At 10% on 30-epoch cased BERT-base, continuous targets outperformed hard pseudo-labels ($\tau=0.5$) by **3.27 F1 points** (95% interval [2.80, 3.76]). Both runs used the same five-fold teachers, initialization, $\alpha=12$ and update budget.
- **Acceptance rule.** Under the development precision floor set by Hard-ATGL's default development precision, unit-weight **Paired Soft-BCE** led Soft-ATGL on all five draws (**71.06 vs. 69.49** mean test F1). Its average precision before capping was also higher (**81.17 vs. 78.98**).
- **Split-first three-seed DWIE external validation.** Partitioning 561 fitting and 141 fold-0 development documents before building the 61-relation vocabulary and coupled 50% omission masks, dev-selected cased BERT-base Paired Soft-ATGL beat ATLoss fine-tuning by **+3.49** F1 ([2.30, 4.75], $p_{\mathrm{boot}}<0.0002$) under uniform omission and **+1.92** ([0.83, 3.05], $p_{\mathrm{boot}}=0.0004$) under structured omission across three seeds (1337, 2027, 3407), and beat dev-selected Hard-ATGL by **+4.34** and **+3.21** points.

<p align="center">
  <img src="assets/fig3_draw_tradeoff.png" alt="Five-draw Paired Soft-ATGL vs Hard-ATGL trade-off at 5% budget" width="90%">
</p>
<p align="center"><em>Figure 3 compares Paired Soft-ATGL and Hard-ATGL across five 5% audit samples (four sharing the seed-1337 warm-start and optimization seed) on Re-DocRED (RoBERTa-large, zero offset).</em></p>

#### Prompted LLM teachers (Supplement S5.13, Table S23)

This post hoc comparison used RoBERTa-large Soft-ATGL students ($\alpha=8$, $\lambda_g=1$, zero offset). Mean test micro-F1 on 500 Re-DocRED documents covered seeds 1337 and 2027. The 5% reference was **74.32** for those two runs and **74.05** across the five samples above.

| Teacher | 5% | 10% |
| :-- | --: | --: |
| Five-fold RoBERTa-large | **74.32** | **75.78** |
| GLM-5-3-Flash | 62.45 | 64.99 |
| Qwen3.8-27B (local 4-bit) | 61.61 | 64.80 |
| DeepSeek-v4-1-Flash (economy) | 60.28 | 63.75 |

All three LLMs used one zero-shot prompt with up to 24 proposals per document and three confidence tiers calibrated out of fold on the same audits. Student initialization, batch order and 724 updates per seed were fixed. Teacher compute varied. Supplement S5.13 and Table S23 give protocol details.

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
│   ├── run_m1_paid_only_roberta.py # Symmetric 5% RoBERTa-large paid-only weight sweep & ATLoss
│   ├── analyze_m2_ablation_rules.py # Three-rule matched lambda_g=0 vs. lambda_g=1 ablation
│   ├── run_m4_neural_drht.py       # Independent DR-HT evaluation on frozen neural extractors
│   ├── run_m6_dwie_splitfirst.py   # Split-first 3-seed cased DWIE validation pipeline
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
# Step 0: Warm-start ATLOP on original (unrevised) training labels (10 epochs; saves warm_start.pt at update 2896)
PYTHONPATH=. python scripts/run.py train \
  --variant atlop_orig \
  --data-dir data/processed \
  --model-name-or-path roberta-large \
  --model-tag roberta-large \
  --dev-track audit_split_dev \
  --budget 0.0 --epochs 10 --save-update 2896 \
  --encoder-lr 3e-5 --head-lr 1e-4 --grad-accum 8 --grad-checkpointing --bf16 \
  --seed 1337 --audit-seed 1337 --select-last --defer-eval \
  --output-dir runs/roberta_b05_s1337/atlop_orig

# Step 1: Train 5-fold cross-fitted audit teachers (5% budget, 724 updates/fold, seed 1337)
PYTHONPATH=. python scripts/run.py train-audit-teachers \
  --data-dir data/processed \
  --model-name-or-path roberta-large \
  --model-tag roberta-large \
  --init-checkpoint runs/roberta_b05_s1337/atlop_orig/warm_start.pt \
  --dev-track audit_split_dev \
  --budget 0.05 --max-updates 724 --temperature 1.0 \
  --encoder-lr 3e-5 --head-lr 1e-4 --grad-accum 8 --grad-checkpointing --bf16 \
  --seed 1337 --audit-seed 1337 \
  --output-dir runs/roberta_b05_s1337/teachers

# Step 2: Train Paired Soft-ATGL student (alpha=8.0, lambda_g=1.0, unsaturated margins; use soft_bce_paired for Soft-BCE)
PYTHONPATH=. python scripts/run.py train \
  --variant soft_atgl_paired \
  --data-dir data/processed \
  --model-name-or-path roberta-large \
  --model-tag roberta-large \
  --init-checkpoint runs/roberta_b05_s1337/atlop_orig/warm_start.pt \
  --imputer-dir runs/roberta_b05_s1337/teachers \
  --dev-track audit_split_dev \
  --budget 0.05 --max-updates 724 --atgl-alpha 8.0 --lambda-g 1.0 --no-bounded-margin \
  --encoder-lr 3e-5 --head-lr 1e-4 --grad-accum 8 --grad-checkpointing --bf16 \
  --seed 1337 --audit-seed 1337 --select-last --defer-eval \
  --output-dir runs/roberta_b05_s1337/soft_atgl_paired

# Step 3: Score checkpoint on the sealed test split
PYTHONPATH=. python scripts/run.py eval \
  --checkpoint runs/roberta_b05_s1337/soft_atgl_paired/best.pt \
  --data-dir data/processed --eval-split test_sealed --dev-track audit_split_dev \
  --audit-seed 1337 \
  --output-dir runs/roberta_b05_s1337/eval_soft_atgl
```

**30-epoch cased BERT-base suite & matched-teacher Hard-Pseudo-ATGL ablation:**

```bash
PYTHONPATH=. python scripts/run_bert_30ep.py --mode full_suite --model-name-or-path bert-base-cased
PYTHONPATH=. python scripts/run_hard_pseudo_control.py --model-name-or-path bert-base-cased
```

**DR-HT & active stratified auditing simulation (CPU-only):**

```bash
# Step A: Run base Monte Carlo simulation (writes runs/active_audit_mc_sim/results.json)
PYTHONPATH=. python scripts/run_active_audit_sim.py

# Step B: Replay with matched fold-uniform DR-HT & between-fold covariance diagnostics
PYTHONPATH=. python scripts/run_active_audit_sim_v2.py --output-dir runs/active_audit_mc_sim_v2
```

**Archive-dependent revision & verification analyses** *(require prerequisite training outputs, score/margin caches, or preprocessed external datasets under `runs/` and `data/` rather than a bare checkout)*:

- **Paid-only 5% RoBERTa-large sweep (`scripts/run_m1_paid_only_roberta.py`):** expects two-seed warm starts (`runs/phase1_roberta_large/s{1337,2027}/atlop_orig/warm_start.pt`), five-fold teacher caches (`runs/audit_imputer/roberta-large_s{1337,2027}/audit_split_dev_b0.05_a{1337,2027}/`), and archived baseline runs (`b05_finetune_atgl_a16.5`, `b05_soft_atgl_paired_a8.0`) produced by `scripts/run.py`, plus `ROBERTA_LARGE_PATH` (default `roberta-large`).
- **Three-rule $\lambda_g=0$ vs. $\lambda_g=1$ ablation (`scripts/analyze_m2_ablation_rules.py`):** expects `manifests/kbs_controls_plan.json` (and `runs/phase4_kbs_controls/plan.json`), frozen paid-dev/sealed metadata from `scripts/eval_major_revision_sealed.py`, trained $\lambda_g=0$ controls from `scripts/run_kbs_ablation.py`, and cached top-4 margin files from `scripts/cache_kbs_control_scores.py`.
- **Independent neural DR-HT auditing (`scripts/run_m4_neural_drht.py`):** expects the four dense FP32 margin caches (`198,670 × 96`) and metadata JSONs under `runs/final_sealed_test_matched_ablations/margins/` exported from the frozen RoBERTa-large Paired Soft-ATGL checkpoints.
- **Split-first 3-seed cased DWIE validation (`scripts/run_m6_dwie_splitfirst.py`):** requires `pyarrow` (in `requirements.txt`), raw DWIE parquet/metadata files under `data/external/dwie/`, prior fold assignments from `scripts/prepare_external.py` (`data/processed/external/dwie/sealed/clean_train.json`), and a cased BERT checkpoint via `BERT_CASED_PATH` (default `bert-base-cased`).

```bash
# Run once the corresponding prerequisite artifacts above are generated:
PYTHONPATH=. python scripts/run_m1_paid_only_roberta.py
PYTHONPATH=. python scripts/analyze_m2_ablation_rules.py
PYTHONPATH=. python scripts/run_m4_neural_drht.py
PYTHONPATH=. python scripts/run_m6_dwie_splitfirst.py
```

### 4. Unit Tests

Run the CPU test suite (loss identities, official Re-DocRED `Ign-F1` equivalence, finite-population HT/DR-HT unbiasedness, zero-leakage fold isolation, and external omission masks):

```bash
PYTHONPATH=. pytest tests/ -v
```

---

## Citation

If you use this codebase, please cite the accompanying manuscript (update bibliographic metadata upon publication):

```bibtex
@misc{paired_docre_2026,
  title  = {Paired document audits for document-level relation extraction under systematic label omission},
  author = {Paired-DocRE Authors},
  year   = {2026},
  note   = {Manuscript prepared for Knowledge-Based Systems; public code repository},
  url    = {https://github.com/EdvinCecilia/Paired-DocRE}
}
```

## License

This codebase is released under the [MIT License](LICENSE). Third-party benchmark datasets remain subject to their respective licenses.
