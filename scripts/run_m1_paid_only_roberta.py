#!/usr/bin/env python3
"""M1 Closure: Pure paid-budget (117+29) RoBERTa-large 5% weight selection + 5% ATLoss baseline.

Isolated runner for GPU 0 (`CUDA_VISIBLE_DEVICES=0`):
  - Reuses verified warm starts (`runs/phase1_roberta_large/s{1337,2027}/atlop_orig/warm_start.pt`)
    and 5-fold cross-fitted teachers (`runs/audit_imputer/roberta-large_s{1337,2027}/audit_split_dev_b0.05_a{1337,2027}/`).
  - Trains ONLY the 10 missing 5% student fits in `runs/phase5_m1_paid_only_roberta/s{1337,2027}/`:
      * b05_finetune              (ATLoss fine-tuning, 724 updates)
      * b05_finetune_atgl_a4.0    (Hard-ATGL alpha=4.0, 724 updates)
      * b05_finetune_atgl_a8.0    (Hard-ATGL alpha=8.0, 724 updates)
      * b05_soft_atgl_paired_a4.0 (Paired Soft-ATGL alpha=4.0, lambda_g=1.0, 724 updates)
      * b05_soft_atgl_paired_a16.5(Paired Soft-ATGL alpha=16.5, lambda_g=1.0, 724 updates)
    and references existing `b05_finetune_atgl_a16.5` and `b05_soft_atgl_paired_a8.0` read-only.
  - Strictly selects weights on the 29 paid development documents (`audit_split_dev`) ONLY —
    NEVER touches `dev_clean_499`!
  - Caches FP32 top-4 margin scores on `audit_split_dev` (29 docs) and `test_sealed` (500 docs),
    freezes per-seed paid-only selections (plus 2-seed mean secondary check), and runs
    10,000-draw paired document bootstrap across zero-offset, paid-dev max-F1, and paid-dev
    precision floor operating rules.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.analyze_kbs_controls import added_flags, counts
from scripts.cache_kbs_control_scores import file_hash, load_docs, ordered_hash
from scripts.eval_major_revision_sealed import label_matrix, operating_points
from scripts.kbs_threshold_sweep import select_offsets
from scripts.run_final_sealed_eval import load_frozen_model
from src.data import canonical_pairs, load_rel2id
from src.train import dataset, forward, microbatch, read_json, save_json

PYTHON = sys.executable
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
RUNS = ROOT / "runs"
ROBERTA = Path(os.environ.get("ROBERTA_LARGE_PATH", str(ROOT / "weights" / "roberta-large"))) if (ROOT / "weights" / "roberta-large").exists() else os.environ.get("ROBERTA_LARGE_PATH", "roberta-large")
OUT_ROOT = RUNS / "phase5_m1_paid_only_roberta"
SEEDS = (1337, 2027)
ALPHAS = (4.0, 8.0, 16.5)


def run_cmd(cmd: list[str], desc: str):
    print(f"\n[M1] >>> {desc}", flush=True)
    print("  CMD:", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[M1] <<< DONE {desc} in {(time.monotonic()-t0)/60.0:.2f} min", flush=True)


def model_dir(seed: int, name: str) -> Path:
    if name in ("b05_finetune_atgl_a16.5", "b05_soft_atgl_paired_a8.0"):
        return RUNS / f"phase1_roberta_large/s{seed}" / name
    return OUT_ROOT / f"s{seed}" / name


def train_missing():
    for seed in SEEDS:
        warm = RUNS / f"phase1_roberta_large/s{seed}/atlop_orig/warm_start.pt"
        imp05 = RUNS / f"audit_imputer/roberta-large_s{seed}/audit_split_dev_b0.05_a{seed}"
        assert warm.is_file(), f"Missing warm start: {warm}"
        assert (imp05 / "manifest.json").is_file(), f"Missing teacher cache: {imp05}"

        # Verify warm start and teacher cache match existing phase1 b05 runs
        ex_soft = read_json(RUNS / f"phase1_roberta_large/s{seed}/b05_soft_atgl_paired_a8.0/config.json")
        assert ex_soft["init_checkpoint_sha256"] == file_hash(warm), "Warm-start hash mismatch!"
        assert ex_soft["imputer_manifest_sha256"] == file_hash(imp05 / "manifest.json"), "Teacher cache hash mismatch!"

        base_args = [
            PYTHON, "scripts/run.py", "train",
            "--data-dir", str(DATA), "--runs-dir", str(RUNS), "--dev-track", "audit_split_dev",
            "--seed", str(seed), "--audit-seed", str(seed), "--model-tag", "roberta-large",
            "--model-name-or-path", str(ROBERTA), "--device", "cuda",
            "--encoder-lr", "3e-5", "--head-lr", "1e-4", "--warmup-ratio", "0.06",
            "--weight-decay", "0.01", "--grad-clip", "1.0", "--grad-accum", "8",
            "--grad-checkpointing", "--bf16", "--budget", "0.05",
            "--max-updates", "724", "--init-checkpoint", str(warm),
            "--select-last", "--defer-eval",
        ]

        specs = [
            ("b05_finetune", ["--variant", "finetune"]),
            ("b05_finetune_atgl_a4.0", ["--variant", "finetune_atgl", "--atgl-alpha", "4.0", "--no-bounded-margin"]),
            ("b05_finetune_atgl_a8.0", ["--variant", "finetune_atgl", "--atgl-alpha", "8.0", "--no-bounded-margin"]),
            ("b05_soft_atgl_paired_a4.0", ["--variant", "soft_atgl_paired", "--atgl-alpha", "4.0", "--lambda-g", "1.0", "--no-bounded-margin", "--imputer-dir", str(imp05)]),
            ("b05_soft_atgl_paired_a16.5", ["--variant", "soft_atgl_paired", "--atgl-alpha", "16.5", "--lambda-g", "1.0", "--no-bounded-margin", "--imputer-dir", str(imp05)]),
        ]

        for name, extra in specs:
            out_dir = model_dir(seed, name)
            if (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
                print(f"[M1] Skipping already-trained s{seed}/{name}", flush=True)
            else:
                run_cmd(base_args + extra + ["--output-dir", str(out_dir)], f"Train s{seed}/{name}")

            # Paid-dev evaluation ONLY (never dev_clean_499!)
            paid_out = out_dir / "audit_split_dev"
            if not (paid_out / "metrics.json").is_file():
                run_cmd([
                    PYTHON, "scripts/run.py", "eval",
                    "--data-dir", str(DATA), "--dev-track", "audit_split_dev",
                    "--eval-split", "audit_split_dev", "--audit-seed", str(seed),
                    "--device", "cuda", "--checkpoint", str(out_dir / "best.pt"),
                    "--output-dir", str(paid_out),
                ], f"Paid-dev eval s{seed}/{name}")


def cache_top4_scores(split: str, all_names: list[str], rel2id: dict):
    """Cache FP32 top-4 margin scores for all M1 models on `paid` (29 docs) or `test` (500 docs)."""
    cache_dir = OUT_ROOT / "scores"
    cache_dir.mkdir(parents=True, exist_ok=True)
    docs = load_docs(split)
    digest = ordered_hash(docs)
    gold = []
    for d in docs:
        pairs = canonical_pairs(len(d["vertexSet"]))
        gold.append(label_matrix(d, pairs, rel2id, (len(pairs), 96)))
    n_gold = np.array([int(a.sum()) for a in gold])
    row_ptr = np.cumsum([0] + [len(a) for a in gold])
    targets = np.concatenate(gold)
    ids = np.repeat(np.arange(len(docs)), np.diff(row_ptr) * 4).astype(np.int16)

    device = torch.device("cuda")
    model = None
    batches = None
    args = None

    for seed in SEEDS:
        for name in all_names:
            dpath = model_dir(seed, name)
            ckpt = dpath / "best.pt"
            sha = file_hash(ckpt)
            dest = cache_dir / f"{seed}_{name}_{split}.npz"
            if dest.exists():
                with np.load(dest, allow_pickle=False) as z:
                    if str(z["checkpoint"]) == sha and str(z["data_hash"]) == digest:
                        continue

            t0 = time.monotonic()
            cfg = read_json(dpath / "config.json")
            assert cfg["select_last"] and cfg["max_updates"] == 724 and cfg["budget"] == 0.05
            assert not (set(cfg["audited_ids"]) & {d.get("doc_id") for d in docs})

            if model is None:
                model, tok, args, _ = load_frozen_model(ckpt, rel2id, device, False)
                model.eval()
                encoded = dataset(docs, tok, rel2id, args, "rev")
                fields = ("input_ids", "attention_mask", "entity_pos", "hts", "num_pairs")
                batches = [{k: b[k] for k in fields} for i in range(len(docs)) for b in (microbatch(encoded, i),)]
            else:
                saved = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
                assert saved["update"] == 724
                model.load_state_dict(saved["model"])
                del saved

            blocks, indices = [], []
            with torch.inference_mode():
                for batch in batches:
                    logits = forward(model, batch, args, bf16=False)["logits"].float()
                    vals, idx = logits[:, 1:].topk(4, dim=1)
                    blocks.append((vals - logits[:, :1]).cpu().numpy())
                    indices.append(idx.cpu().numpy())
            scores, top = np.concatenate(blocks), np.concatenate(indices)
            assert np.isfinite(scores).all() and scores.shape == (len(targets), 4)
            correct = np.take_along_axis(targets, top, axis=1)

            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as fp:
                np.savez(
                    fp, scores=scores.ravel(), correct=correct.ravel(), doc=ids,
                    gold=n_gold, relation=top.astype(np.uint8).ravel() + 1, rows=row_ptr,
                    checkpoint=sha, data_hash=digest,
                )
            tmp.replace(dest)
            print(f"[M1 cache] Saved {dest.name} in {time.monotonic()-t0:.1f}s", flush=True)

    if model is not None:
        del model
        torch.cuda.empty_cache()


def eval_at_delta(z: dict, delta: float, flags: np.ndarray, support: np.ndarray, weights: np.ndarray):
    n = len(z["gold"])
    if not np.isfinite(delta):
        nan_arr = np.full(len(weights), np.nan, dtype=np.float64)
        return {
            "delta": None,
            "feasible": False,
            "predicted_triples": 0,
            "point": {"f1": None, "precision": None, "recall": None, "revised_only_recall": None},
            "boot": {"f1": nan_arr, "precision": nan_arr, "recall": nan_arr, "revised_only_recall": nan_arr},
        }
    scores = z["scores"].astype(np.float64)
    selected = scores > delta
    cc = counts(z, delta)
    is_add = flags[np.arange(len(flags))[:, None], z["relation"].reshape(-1, 4)].ravel()
    pred_add = is_add & selected
    assert np.all(z["correct"][pred_add])
    ac = np.bincount(z["doc"][pred_add], minlength=n)
    record = np.column_stack([cc, support, ac])
    g, p, t, n_add, a = (weights @ record).T
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where((g + p) > 0, 200.0 * t / (g + p), 0.0)
        prec = np.where(p > 0, 100.0 * t / p, 0.0)
        rec = np.where(g > 0, 100.0 * t / g, 0.0)
        rev_r = np.where(n_add > 0, 100.0 * a / n_add, 0.0)
    return {
        "delta": float(delta),
        "feasible": True,
        "predicted_triples": int(cc[:, 1].sum()),
        "point": {"f1": float(f1[0]), "precision": float(prec[0]), "recall": float(rec[0]), "revised_only_recall": float(rev_r[0])},
        "boot": {"f1": f1, "precision": prec, "recall": rec, "revised_only_recall": rev_r},
    }


def boot_contrast(left_boots: list[np.ndarray], right_boots: list[np.ndarray]):
    diff = np.stack([l - r for l, r in zip(left_boots, right_boots)])
    m = diff.mean(axis=0)
    if not np.isfinite(m).all():
        return {"delta": None, "ci_95": None, "p_boot": None, "p_boot_str": "NA", "per_seed": [None if not np.isfinite(diff[i, 0]) else float(diff[i, 0]) for i in range(len(left_boots))]}
    draws = m[1:]
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    p = min(1.0, 2.0 * min(float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0))))
    return {
        "delta": float(m[0]),
        "ci_95": [float(ci[0]), float(ci[1])],
        "p_boot": p,
        "p_boot_str": "<0.0002" if p == 0.0 else f"{p:.4f}",
        "per_seed": [float(diff[i, 0]) for i in range(len(left_boots))],
    }


def analyze_all(all_names: list[str], rel2id: dict):
    cache_dir = OUT_ROOT / "scores"
    flags, support = added_flags()
    weights = np.random.default_rng(0).multinomial(500, np.full(500, 1.0 / 500.0), 10_000)
    weights = np.vstack([np.ones(500), weights])
    paid_sample = np.arange(29)[None, :]

    def load_npz(seed: int, name: str, split: str):
        with np.load(cache_dir / f"{seed}_{name}_{split}.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    # Step 1: Strictly paid-dev selection (ONLY audit_split_dev 29 docs!)
    paid_dev_table = {str(s): {} for s in SEEDS}
    for seed in SEEDS:
        for name in all_names:
            zp = load_npz(seed, name, "paid")
            cc = counts(zp, 0.0)
            g, p, t = cc.sum(axis=0)
            f1 = 200.0 * t / max(1, g + p)
            prec = 100.0 * t / max(1, p)
            rec = 100.0 * t / max(1, g)
            paid_dev_table[str(seed)][name] = {
                "paid_dev_f1": float(f1),
                "paid_dev_precision": float(prec),
                "paid_dev_recall": float(rec),
                "paid_dev_preds": int(p),
            }

    # Per-seed paid-only selections (strictest single-draw budget, tie-break by smaller alpha)
    per_seed_selected = {}
    for seed in SEEDS:
        best_hard = max(ALPHAS, key=lambda a: (paid_dev_table[str(seed)][f"b05_finetune_atgl_a{a:.1f}"]["paid_dev_f1"], -a))
        best_soft = max(ALPHAS, key=lambda a: (paid_dev_table[str(seed)][f"b05_soft_atgl_paired_a{a:.1f}"]["paid_dev_f1"], -a))
        per_seed_selected[str(seed)] = {
            "hard_alpha": best_hard,
            "soft_alpha": best_soft,
            "hard_name": f"b05_finetune_atgl_a{best_hard:.1f}",
            "soft_name": f"b05_soft_atgl_paired_a{best_soft:.1f}",
        }

    # Secondary two-seed mean paid-only selection
    mean_best_hard = max(
        ALPHAS,
        key=lambda a: (np.mean([paid_dev_table[str(s)][f"b05_finetune_atgl_a{a:.1f}"]["paid_dev_f1"] for s in SEEDS]), -a),
    )
    mean_best_soft = max(
        ALPHAS,
        key=lambda a: (np.mean([paid_dev_table[str(s)][f"b05_soft_atgl_paired_a{a:.1f}"]["paid_dev_f1"] for s in SEEDS]), -a),
    )

    # Also compute full official test metrics (Ign-F1, Inter-F1, LT-50) via scripts/run.py eval on test_sealed for b05_finetune and all new models
    # First evaluate all models under zero-offset, dev-F1, and paid-dev precision floor (both against selected hard & a16.5 hard)
    eval_grid = {}
    for seed in SEEDS:
        # Reference floor 1: Hard-ATGL a=16.5 default paid-dev precision (paper convention)
        # Reference floor 2: Per-seed paid-selected Hard-ATGL default paid-dev precision
        floors = {}
        for ftag, hname in (
            ("hard_a16.5", "b05_finetune_atgl_a16.5"),
            ("hard_paid_selected", per_seed_selected[str(seed)]["hard_name"]),
        ):
            hp = load_npz(seed, hname, "paid")
            _, p_h, t_h = counts(hp, 0.0).sum(axis=0)
            floors[ftag] = float(t_h / max(1, p_h))

        for name in all_names:
            zp = load_npz(seed, name, "paid")
            zt = load_npz(seed, name, "test")
            off_std = select_offsets(zp["scores"], zp["correct"], zp["doc"], zp["gold"], paid_sample, np.array([floors["hard_a16.5"]]))
            off_sel = select_offsets(zp["scores"], zp["correct"], zp["doc"], zp["gold"], paid_sample, np.array([floors["hard_paid_selected"]]))
            eval_grid[(seed, name)] = {
                "zero": eval_at_delta(zt, 0.0, flags, support, weights),
                "f1": eval_at_delta(zt, float(off_std["f1"][0]), flags, support, weights),
                "floor_a16.5": eval_at_delta(zt, float(off_std["floor"][0]), flags, support, weights),
                "floor_paid_sel": eval_at_delta(zt, float(off_sel["floor"][0]), flags, support, weights),
            }

    # Run full sealed test metrics (including Ign-F1, Inter-F1, LT-50) for every new model
    full_test_metrics = {}
    for seed in SEEDS:
        for name in all_names:
            dpath = model_dir(seed, name)
            sealed_dir = OUT_ROOT / "sealed_test" / f"s{seed}" / name
            if not (sealed_dir / "metrics.json").is_file():
                run_cmd([
                    PYTHON, "scripts/run.py", "eval",
                    "--data-dir", str(DATA), "--raw-dir", str(RAW),
                    "--dev-track", "audit_split_dev", "--eval-split", "test_sealed",
                    "--audit-seed", str(seed), "--device", "cuda",
                    "--checkpoint", str(dpath / "best.pt"), "--output-dir", str(sealed_dir),
                ], f"Sealed test full eval s{seed}/{name}")
            m = read_json(sealed_dir / "metrics.json")
            full_test_metrics[f"s{seed}_{name}"] = {
                "f1": 100.0 * m["f1"],
                "ign_f1": 100.0 * m["ign_f1_orig"],
                "precision": 100.0 * m["precision"],
                "recall": 100.0 * m["recall"],
                "inter_f1": 100.0 * m["inter_f1"],
                "lt50": 100.0 * m["long_tail_bottom50_f1"],
                "rev_r": 100.0 * m["revised_only_recall"],
            }

    # Build summary tables & paired bootstrap contrasts
    summary = {
        "seeds": list(SEEDS),
        "alphas": list(ALPHAS),
        "paid_dev_selection": {
            "per_seed": per_seed_selected,
            "two_seed_mean_secondary": {"hard_alpha": mean_best_hard, "soft_alpha": mean_best_soft},
            "paid_dev_table": paid_dev_table,
        },
        "grid_means": {},
        "full_test_metrics_by_seed": full_test_metrics,
        "full_test_metrics_2seed_mean": {},
        "contrasts": {},
    }

    def safe_mean(vals):
        valid = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(valid)) if len(valid) == len(vals) and valid else None

    for name in all_names:
        summary["grid_means"][name] = {
            rule: {
                m: safe_mean([eval_grid[(s, name)][rule]["point"][m] for s in SEEDS])
                for m in ("f1", "precision", "recall", "revised_only_recall")
            }
            for rule in ("zero", "f1", "floor_a16.5", "floor_paid_sel")
        }
        summary["full_test_metrics_2seed_mean"][name] = {
            k: float(np.mean([full_test_metrics[f"s{s}_{name}"][k] for s in SEEDS]))
            for k in ("f1", "ign_f1", "precision", "recall", "inter_f1", "lt50", "rev_r")
        }

    # Key paired bootstrap contrasts
    contrast_specs = [
        # 1. Strict per-seed paid-only selected Soft-ATGL vs per-seed paid-only selected Hard-ATGL
        ("paid_selected_soft_vs_hard_zero",
         [eval_grid[(s, per_seed_selected[str(s)]["soft_name"])]["zero"] for s in SEEDS],
         [eval_grid[(s, per_seed_selected[str(s)]["hard_name"])]["zero"] for s in SEEDS]),
        ("paid_selected_soft_vs_hard_dev_f1",
         [eval_grid[(s, per_seed_selected[str(s)]["soft_name"])]["f1"] for s in SEEDS],
         [eval_grid[(s, per_seed_selected[str(s)]["hard_name"])]["f1"] for s in SEEDS]),
        ("paid_selected_soft_vs_hard_floor",
         [eval_grid[(s, per_seed_selected[str(s)]["soft_name"])]["floor_paid_sel"] for s in SEEDS],
         [eval_grid[(s, per_seed_selected[str(s)]["hard_name"])]["floor_paid_sel"] for s in SEEDS]),
        # 2. Per-seed paid-selected Soft-ATGL vs 5% ATLoss fine-tuning
        ("paid_selected_soft_vs_atloss_zero",
         [eval_grid[(s, per_seed_selected[str(s)]["soft_name"])]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_finetune")]["zero"] for s in SEEDS]),
        # 3. Transferred Soft-ATGL a=8 vs 5% ATLoss fine-tuning
        ("soft_a8_vs_atloss_zero",
         [eval_grid[(s, "b05_soft_atgl_paired_a8.0")]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_finetune")]["zero"] for s in SEEDS]),
        # 4. Same-weight contrasts at alpha = 4, 8, 16.5 (zero offset)
        ("same_alpha_4.0_zero",
         [eval_grid[(s, "b05_soft_atgl_paired_a4.0")]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_finetune_atgl_a4.0")]["zero"] for s in SEEDS]),
        ("same_alpha_8.0_zero",
         [eval_grid[(s, "b05_soft_atgl_paired_a8.0")]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_finetune_atgl_a8.0")]["zero"] for s in SEEDS]),
        ("same_alpha_16.5_zero",
         [eval_grid[(s, "b05_soft_atgl_paired_a16.5")]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_finetune_atgl_a16.5")]["zero"] for s in SEEDS]),
        # 5. Soft a=8 vs Soft a=4 / a=16.5
        ("soft_a8_vs_soft_a4_zero",
         [eval_grid[(s, "b05_soft_atgl_paired_a8.0")]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_soft_atgl_paired_a4.0")]["zero"] for s in SEEDS]),
        ("soft_a8_vs_soft_a16.5_zero",
         [eval_grid[(s, "b05_soft_atgl_paired_a8.0")]["zero"] for s in SEEDS],
         [eval_grid[(s, "b05_soft_atgl_paired_a16.5")]["zero"] for s in SEEDS]),
    ]
    for cname, left_list, right_list in contrast_specs:
        summary["contrasts"][cname] = {
            m: boot_contrast([x["boot"][m] for x in left_list], [x["boot"][m] for x in right_list])
            for m in ("f1", "precision", "recall", "revised_only_recall")
        }

    save_json(OUT_ROOT / "summary.json", summary)
    print("\n=== M1 PAID-ONLY 5% ROBERTA-LARGE SUMMARY ===", flush=True)
    print("Per-seed paid-dev selections:", json.dumps(per_seed_selected, indent=2), flush=True)
    print(f"2-seed mean paid-dev secondary: Hard a={mean_best_hard}, Soft a={mean_best_soft}", flush=True)
    for name in all_names:
        m = summary["full_test_metrics_2seed_mean"][name]
        p_dev = np.mean([paid_dev_table[str(s)][name]["paid_dev_f1"] for s in SEEDS])
        print(f"  {name:28s} | paid_dev={p_dev:5.2f} | test F1={m['f1']:5.2f} Ign={m['ign_f1']:5.2f} P={m['precision']:5.2f} R={m['recall']:5.2f} Inter={m['inter_f1']:5.2f} LT50={m['lt50']:5.2f} RevR={m['rev_r']:5.2f}", flush=True)
    for cname, c in summary["contrasts"].items():
        print(f"  [{cname:34s}] dF1={c['f1']['delta']:+.2f} {c['f1']['ci_95']} (p={c['f1']['p_boot_str']}, seeds={c['f1']['per_seed']})", flush=True)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_names = [
        "b05_finetune",
        "b05_finetune_atgl_a4.0",
        "b05_finetune_atgl_a8.0",
        "b05_finetune_atgl_a16.5",
        "b05_soft_atgl_paired_a4.0",
        "b05_soft_atgl_paired_a8.0",
        "b05_soft_atgl_paired_a16.5",
    ]
    train_missing()
    rel2id = load_rel2id(DATA / "rel2id.json")
    cache_top4_scores("paid", all_names, rel2id)
    cache_top4_scores("test", all_names, rel2id)
    analyze_all(all_names, rel2id)


if __name__ == "__main__":
    main()
