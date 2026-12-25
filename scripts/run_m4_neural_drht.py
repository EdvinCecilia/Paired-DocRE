#!/usr/bin/env python3
"""M4 Closure: Independent neural DR-HT corpus evaluation on trained Paired Soft-ATGL models.

Zero retraining and zero GPU required. Loads the four frozen dense FP32 margin
matrices (198,670 x 96) archived for RoBERTa-large Paired Soft-ATGL (5% and 10%
training budgets, seeds 1337 and 2027) on the 500 official Re-DocRED test
documents (disjoint from the 2,924-document training pool).

Simulates 1,000 independent fold-uniform whole-document evaluation audits at
5% (n=25 / 500; n=22 / 443) and 10% (n=50 / 500; n=44 / 443), comparing matched
fold-uniform HT and cross-fitted ridge DR-HT on:
  1. neural_brier_risk  : mean document Brier loss of the fixed neural extractor
  2. neural_fn_total    : corpus total missed revised triples (deployed top-4 cap, margin>0)
  3. neural_fp_total    : corpus total unsupported predictions (deployed top-4 cap, margin>0)
  (and on the 443 strict-aligned subset, also original-vs-revised omission count)

Evaluates:
  - Primary probability link    : sigmoid(Delta) (repository standard, src/train.py:217)
  - Sensitivity link            : min(1, exp(Delta) / alpha) (ATGL inverse link, alpha=8)
  - Pre-audit covariate sets    :
      (a) neural_struct : document structure + original-DocRED triple density + fixed neural plug-in features
      (b) struct_only   : document structure + original-DocRED triple density only
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_active_audit_sim as orig_sim
import run_active_audit_sim_v2 as v2_sim
from src.data import canonical_pairs, load_rel2id
from src.train import evaluation_data, file_digest, read_json

MARGINS_DIR = ROOT / "runs" / "final_sealed_test_matched_ablations" / "margins"
OUTPUT_DIR = ROOT / "runs" / "m4_neural_drht"
DRAWS = 1_000
MASTER_SEED = 2026
MODELS = (
    ("b05_s1337", "roberta_b05_soft_atgl_paired_a8.0_s1337", 8.0),
    ("b05_s2027", "roberta_b05_soft_atgl_paired_a8.0_s2027", 8.0),
    ("b10_s1337", "roberta_b10_soft_atgl_paired_a8.0_s1337", 8.0),
    ("b10_s2027", "roberta_b10_soft_atgl_paired_a8.0_s2027", 8.0),
)


def doc_text_key(doc: dict) -> str:
    return json.dumps(doc["sents"], ensure_ascii=False)


def assign_balanced_preaudit_folds(n_pairs: np.ndarray, titles: list[str], k: int = 5) -> np.ndarray:
    """Deterministic snake-order 5-fold assignment using ONLY pre-audit pair count and title."""
    order = sorted(range(len(titles)), key=lambda i: (-int(n_pairs[i]), titles[i]))
    folds = np.empty(len(titles), dtype=np.int64)
    for pos, idx in enumerate(order):
        block, rem = divmod(pos, k)
        folds[idx] = rem if (block % 2 == 0) else (k - 1 - rem)
    return folds


def standardize_with_intercept(feats: np.ndarray) -> np.ndarray:
    mu = feats.mean(axis=0)
    sd = np.maximum(feats.std(axis=0), 1e-12)
    z = (feats - mu) / sd
    return np.column_stack([np.ones(len(z), dtype=np.float64), z])


def run_fold_uniform_drht(
    x: np.ndarray,
    folds: np.ndarray,
    outcomes: np.ndarray,
    scale: np.ndarray,
    target_names: tuple[str, ...],
    budgets: tuple[tuple[str, int], ...],
    draws: int = DRAWS,
    seed: int = MASTER_SEED,
):
    """Run matched fold-uniform HT vs cross-fitted ridge DR-HT on identical evaluation draws."""
    fold_ids = np.unique(folds)
    fold_rows = [np.flatnonzero(folds == f) for f in fold_ids]
    truth = outcomes.sum(axis=0) / scale

    # Nested fold-uniform orders per draw (fixed across budgets for clean variance comparison)
    orders = [
        [np.random.default_rng(child).permutation(rows)
         for child, rows in zip(stream.spawn(len(fold_ids)), fold_rows)]
        for stream in np.random.SeedSequence(seed).spawn(draws)
    ]

    out = {}
    for b_label, n_total in budgets:
        q, r = divmod(n_total, len(fold_ids))
        fold_sizes = [q + (1 if idx < r else 0) for idx in range(len(fold_ids))]
        assert sum(fold_sizes) == n_total
        pi_by_fold = np.array([nk / len(rows) for nk, rows in zip(fold_sizes, fold_rows)])
        weights = np.repeat(1.0 / pi_by_fold, fold_sizes)

        ht_est = np.empty((draws, len(target_names)), dtype=np.float64)
        ht_var = np.empty((draws, len(target_names)), dtype=np.float64)
        dr_fold_est = np.empty((draws, len(fold_ids), len(target_names)), dtype=np.float64)
        dr_var = np.empty((draws, len(target_names)), dtype=np.float64)

        for draw in range(draws):
            sampled = [ord_f[:nk] for ord_f, nk in zip(orders[draw], fold_sizes)]
            selected = np.concatenate(sampled)
            samples = [(rows_s, len(rows_all)) for rows_s, rows_all in zip(sampled, fold_rows)]

            obs = outcomes[selected]
            ht_est[draw] = (weights @ obs) / scale
            ht_var[draw] = orig_sim.stratified_variance(outcomes, samples) / (scale ** 2)

            control = orig_sim.cross_fitted_control(x, folds, selected, weights, obs)
            residuals = np.zeros_like(outcomes)
            residuals[selected] = obs - control[selected]
            dr_fold_est[draw] = v2_sim.fold_contributions(control, residuals, selected, weights, fold_rows, scale)
            dr_var[draw] = orig_sim.stratified_variance(residuals, samples) / (scale ** 2)

        dr_est = dr_fold_est.sum(axis=1)
        ht_cov = np.abs(ht_est - truth) <= 1.96 * np.sqrt(ht_var)
        dr_cov = np.abs(dr_est - truth) <= 1.96 * np.sqrt(dr_var)

        b_entry = {
            "audit_docs": n_total,
            "population_docs": len(outcomes),
            "folds": [
                {"fold": int(f), "N_k": int(len(rows)), "n_k": int(nk), "pi_d": float(pi)}
                for f, rows, nk, pi in zip(fold_ids, fold_rows, fold_sizes, pi_by_fold)
            ],
            "targets": {},
        }
        for j, tname in enumerate(target_names):
            ht_sum = orig_sim.summarize(ht_est[:, j], truth[j], 0.0, ht_cov[:, j])
            dr_sum = orig_sim.summarize(dr_est[:, j], truth[j], 0.0, dr_cov[:, j])
            rmse_red_pct = 100.0 * (1.0 - dr_sum["rmse"] / ht_sum["rmse"]) if ht_sum["rmse"] > 0 else 0.0
            cov_diag = v2_sim.covariance_diagnostic(dr_fold_est[:, :, j], dr_var[:, j])
            b_entry["targets"][tname] = {
                "truth": float(truth[j]),
                "ht": ht_sum,
                "dr_ht": dr_sum,
                "rmse_reduction_pct": float(rmse_red_pct),
                "between_fold_covariance": cov_diag,
            }
        out[b_label] = b_entry
    return out


def compute_doc_outcomes_and_features(
    margins: np.ndarray,
    gold_flat: np.ndarray,
    row_ptr: np.ndarray,
    struct_feats: np.ndarray,
    alpha: float,
    link: str,
):
    """Compute per-document neural outcomes and strictly pre-audit neural+structural covariates."""
    n_docs = len(row_ptr) - 1
    outcomes = np.empty((n_docs, 3), dtype=np.float64)  # brier_doc, fn_doc, fp_doc
    neural_feats = np.empty((n_docs, 5), dtype=np.float64)

    for d in range(n_docs):
        s, e = int(row_ptr[d]), int(row_ptr[d + 1])
        m = margins[s:e].astype(np.float64)
        y = gold_flat[s:e]  # bool (n_pairs, 96)
        n_pairs = e - s

        if link == "sigmoid":
            # Numerically stable sigmoid
            p = np.where(m >= 0.0, 1.0 / (1.0 + np.exp(-m)), np.exp(m) / (1.0 + np.exp(m)))
        elif link == "inverse_atgl":
            # Clip exponent safely before exp
            p = np.minimum(1.0, np.exp(np.minimum(m, 20.0)) / alpha)
        else:
            raise ValueError(f"Unknown link: {link}")

        # Exact document Brier loss over all 96 * n_pairs candidates
        diff = p - y.astype(np.float64)
        brier_doc = float(np.mean(diff * diff))

        # Exact deployed top-4 cap predictions at default offset delta=0 (matching decode_atlop)
        top4_idx = np.argpartition(m, -4, axis=1)[:, -4:]
        top4_val = np.take_along_axis(m, top4_idx, axis=1)
        pred_mask = np.zeros_like(y, dtype=bool)
        row_arange = np.arange(n_pairs)[:, None]
        pred_mask[row_arange, top4_idx] = top4_val > 0.0

        fn_doc = float(np.sum(y & ~pred_mask))
        fp_doc = float(np.sum(~y & pred_mask))
        n_pred = float(np.sum(pred_mask))

        outcomes[d] = (brier_doc, fn_doc, fp_doc)

        # Strictly pre-audit neural covariates (ZERO access to y!)
        plug_brier = float(np.mean(p * (1.0 - p)))
        mean_p = float(np.mean(p))
        mean_p2 = float(np.mean(p * p))
        pred_rate = n_pred / (96.0 * n_pairs)
        neural_feats[d] = (plug_brier, mean_p, mean_p2, n_pred, pred_rate)

    x_struct = standardize_with_intercept(struct_feats)
    x_neural_struct = standardize_with_intercept(np.hstack([struct_feats, neural_feats]))
    return outcomes, x_struct, x_neural_struct


def main():
    from types import SimpleNamespace

    data_dir = ROOT / "data" / "processed"
    raw_dir = ROOT / "data" / "raw"
    rel2id = load_rel2id(data_dir / "rel2id.json")
    sealed_meta = read_json(data_dir / "test_sealed_meta.json")

    docs, aligned = evaluation_data(
        SimpleNamespace(data_dir=data_dir, raw_dir=raw_dir, eval_split="test_sealed"),
        "test_sealed",
    )
    assert len(docs) == 500 and len(aligned) == 443

    # Verify zero exact-text overlap with paired training pool
    train_pool = read_json(data_dir / "paired_train.json")
    train_texts = {doc_text_key(d) for d in train_pool}
    test_texts = {doc_text_key(d) for d in docs}
    assert not (train_texts & test_texts), "Test/train overlap detected!"

    # Match every one of the 500 test docs to original DocRED dev.json by tokenized text (pre-audit info only)
    orig_dev = read_json(raw_dir / "docred" / "dev.json")
    orig_by_text = {}
    for od in orig_dev:
        k = doc_text_key(od)
        if k not in orig_by_text:
            orig_by_text[k] = od
    assert all(doc_text_key(d) in orig_by_text for d in docs), "Expected all 500 test docs in original dev.json"

    # Build canonical gold matrix & strictly pre-audit structural features for all 500 docs
    gold_blocks = []
    struct_rows = []
    n_pairs_arr = []
    titles = []
    aligned_titles = {d["title"] for d in aligned}
    aligned_mask = np.zeros(len(docs), dtype=bool)
    aligned_orig_omissions = np.zeros(len(docs), dtype=np.float64)
    aligned_by_title = {d["title"]: d for d in aligned}

    for i, doc in enumerate(docs):
        pairs = canonical_pairs(len(doc["vertexSet"]))
        pair_idx = {pair: idx for idx, pair in enumerate(pairs)}
        y = np.zeros((len(pairs), 96), dtype=bool)
        for lb in doc["labels"]:
            y[pair_idx[(lb["h"], lb["t"])], rel2id[lb["r"]] - 1] = True
        gold_blocks.append(y)

        mentions = [{m["sent_id"] for m in cluster} for cluster in doc["vertexSet"]]
        np_d = len(pairs)
        cross_pairs = 2 * sum(
            left.isdisjoint(right) for a, left in enumerate(mentions) for right in mentions[:a]
        )
        cross_density = cross_pairs / np_d if np_d else 0.0
        od = orig_by_text[doc_text_key(doc)]
        orig_count = len({(lb["h"], lb["t"], lb["r"]) for lb in od.get("labels", [])})
        orig_density = orig_count / (96.0 * np_d) if np_d else 0.0

        struct_rows.append((float(np_d), float(cross_pairs), cross_density, float(orig_count), orig_density))
        n_pairs_arr.append(np_d)
        titles.append(doc["title"])

        if doc["title"] in aligned_titles:
            aligned_mask[i] = True
            ad = aligned_by_title[doc["title"]]
            rev_set = {(lb["h"], lb["t"], lb["r"]) for lb in doc["labels"]}
            orig_set = {(lb["h"], lb["t"], lb["r"]) for lb in ad["orig_labels"]}
            aligned_orig_omissions[i] = float(len(rev_set - orig_set))

    row_ptr = np.cumsum([0] + n_pairs_arr)
    gold_flat = np.concatenate(gold_blocks, axis=0)
    assert gold_flat.shape == (198_670, 96), gold_flat.shape
    struct_feats = np.asarray(struct_rows, dtype=np.float64)
    n_pairs_np = np.asarray(n_pairs_arr, dtype=np.int64)

    folds_500 = assign_balanced_preaudit_folds(n_pairs_np, titles, k=5)
    aligned_idx = np.flatnonzero(aligned_mask)
    assert len(aligned_idx) == 443
    folds_443 = assign_balanced_preaudit_folds(
        n_pairs_np[aligned_idx], [titles[i] for i in aligned_idx], k=5
    )

    results = {
        "population_500_docs": 500,
        "population_443_aligned_docs": 443,
        "total_ordered_pairs_500": int(gold_flat.shape[0]),
        "train_test_text_overlap": 0,
        "replicates": DRAWS,
        "master_seed": MASTER_SEED,
        "sealed_sha256": sealed_meta["sha256"],
        "models": {},
    }

    for key, stem, alpha in MODELS:
        meta = read_json(MARGINS_DIR / f"{stem}.json")
        assert meta["sealed_sha256"] == sealed_meta["sha256"]
        assert meta["pair_order"] == "canonical_pairs"
        ckpt_path = ROOT / meta["checkpoint"]
        assert file_digest(ckpt_path) == meta["checkpoint_sha256"]
        margins = np.load(MARGINS_DIR / f"{stem}.npy", mmap_mode="r")
        assert margins.shape == (198_670, 96) and margins.dtype == np.float32
        assert np.isfinite(margins).all()

        model_entry = {
            "stem": stem,
            "checkpoint": meta["checkpoint"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "alpha": alpha,
            "links": {},
        }
        print(f"\n=== Model: {key} ({stem}) ===", flush=True)
        for link in ("sigmoid", "inverse_atgl"):
            outcomes, x_struct, x_neural = compute_doc_outcomes_and_features(
                margins, gold_flat, row_ptr, struct_feats, alpha=alpha, link=link
            )
            scale_500 = np.array([500.0, 1.0, 1.0])
            targets_500 = ("neural_brier_risk", "neural_fn_total", "neural_fp_total")

            link_entry = {
                "population_500": {
                    "neural_struct": run_fold_uniform_drht(
                        x_neural, folds_500, outcomes, scale_500, targets_500,
                        budgets=(("5%", 25), ("10%", 50)), draws=DRAWS, seed=MASTER_SEED,
                    ),
                    "struct_only": run_fold_uniform_drht(
                        x_struct, folds_500, outcomes, scale_500, targets_500,
                        budgets=(("5%", 25), ("10%", 50)), draws=DRAWS, seed=MASTER_SEED,
                    ),
                }
            }

            # Also run strict 443-document aligned sensitivity (including original-vs-revised omissions)
            if link == "sigmoid":
                out_443 = np.column_stack([outcomes[aligned_idx], aligned_orig_omissions[aligned_idx]])
                scale_443 = np.array([443.0, 1.0, 1.0, 1.0])
                targets_443 = ("neural_brier_risk", "neural_fn_total", "neural_fp_total", "orig_omissions_total")
                link_entry["population_443_aligned"] = {
                    "neural_struct": run_fold_uniform_drht(
                        x_neural[aligned_idx], folds_443, out_443, scale_443, targets_443,
                        budgets=(("5%", 22), ("10%", 44)), draws=DRAWS, seed=MASTER_SEED,
                    )
                }

            model_entry["links"][link] = link_entry
            for b in ("5%", "10%"):
                ns = link_entry["population_500"]["neural_struct"][b]["targets"]
                so = link_entry["population_500"]["struct_only"][b]["targets"]
                print(
                    f"  [{link:12s} {b:3s} 500d] "
                    f"Brier={ns['neural_brier_risk']['truth']:.6f} "
                    f"DR-HT(neural+struct) RMSE_red={ns['neural_brier_risk']['rmse_reduction_pct']:+5.1f}% (cov95={100*ns['neural_brier_risk']['dr_ht']['coverage_95']:.1f}%) | "
                    f"DR-HT(struct)={so['neural_brier_risk']['rmse_reduction_pct']:+5.1f}% | "
                    f"FN({ns['neural_fn_total']['truth']:.0f}) red={ns['neural_fn_total']['rmse_reduction_pct']:+5.1f}% | "
                    f"FP({ns['neural_fp_total']['truth']:.0f}) red={ns['neural_fp_total']['rmse_reduction_pct']:+5.1f}%",
                    flush=True,
                )
        results["models"][key] = model_entry

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "results.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(f"\nSaved M4 neural DR-HT results to {out_path}")


if __name__ == "__main__":
    main()
