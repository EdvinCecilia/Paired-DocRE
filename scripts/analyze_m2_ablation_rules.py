#!/usr/bin/env python3
"""M2 Closure: Matched lambda_g=0 vs lambda_g=1 ablation under all three acceptance rules.

Evaluates arms A (Paired Soft-ATGL, lambda_g=1), Z (Paired control, lambda_g=0),
H (Hard-ATGL, alpha=16.5), and B (Paired Soft-BCE, w_+=1) on seeds 1337 and 2027
under:
  1. zero  : zero offset (delta = 0)
  2. f1    : paid-dev max F1 (29 paid development documents)
  3. floor : paid-dev precision floor set by Hard-ATGL default paid-dev precision

Uses the exact frozen selection procedure (`select_offsets` / `operating_points`),
exact 9,885 added-fact flags, and exact 10,000-draw shared document bootstrap
(`np.random.default_rng(0)`) from `scripts/analyze_kbs_controls.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.analyze_kbs_controls import (
    ORIG,
    RULES,
    SEEDS,
    STUDY,
    added_flags,
    check_plan,
    counts,
    load,
    verify_test,
)
from scripts.cache_kbs_control_scores import READ, cache_path, file_hash, model_path
from scripts.eval_major_revision_sealed import operating_points
from scripts.kbs_threshold_sweep import select_offsets
from scripts.run_kbs_ablation import compare


def eval_arm_at_delta(z: dict, delta: float, flags: np.ndarray, support: np.ndarray, weights: np.ndarray):
    """Compute exact document-level counts and 10,000 bootstrap replicate metrics at offset delta."""
    n = len(z["gold"])
    if not np.isfinite(delta):
        return None
    scores = z["scores"].astype(np.float64)
    selected = scores > delta
    cc = counts(z, delta)
    is_add = flags[np.arange(len(flags))[:, None], z["relation"].reshape(-1, 4)].ravel()
    pred_add = is_add & selected
    assert np.all(z["correct"][pred_add]), "Added-fact prediction must be marked correct"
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
        "predicted_triples": int(cc[:, 1].sum()),
        "true_positives": int(cc[:, 2].sum()),
        "added_tp": int(ac.sum()),
        "metrics_boot": {
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "revised_only_recall": rev_r,
        },
        "point": {
            "f1": float(f1[0]),
            "precision": float(prec[0]),
            "recall": float(rec[0]),
            "revised_only_recall": float(rev_r[0]),
        },
    }


def boot_contrast(boot_left: np.ndarray, boot_right: np.ndarray):
    """Paired bootstrap contrast over two seeds (shape [2, 10001])."""
    diff = boot_left - boot_right
    mean_diff = diff.mean(axis=0)
    point = float(mean_diff[0])
    draws = mean_diff[1:]
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    p_le = float(np.mean(draws <= 0.0))
    p_ge = float(np.mean(draws >= 0.0))
    p_boot = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta": point,
        "ci_95": [float(ci[0]), float(ci[1])],
        "p_boot": p_boot,
        "p_boot_str": "<0.0002" if p_boot == 0.0 else f"{p_boot:.4f}",
        "per_seed": [float(diff[0, 0]), float(diff[1, 0])],
    }


def main():
    plan_hash = check_plan()
    flags, support = added_flags()
    weights = np.random.default_rng(0).multinomial(500, np.full(500, 1.0 / 500.0), 10_000)
    weights = np.vstack([np.ones(500), weights])

    arms = ("A", "Z", "H", "B")
    paid_sample = np.arange(29)[None, :]
    report = {
        "plan_hash": plan_hash,
        "post_hoc_extension": True,
        "seeds": list(SEEDS),
        "arms": {"A": "Paired Soft-ATGL (a=8, lambda_g=1)", "Z": "Paired Control (a=8, lambda_g=0)",
                 "H": "Hard-ATGL (a=16.5)", "B": "Paired Soft-BCE (w_+=1)"},
        "paid_dev_floors": {},
        "per_seed": {},
        "summary_by_rule": {},
        "contrasts_by_rule": {},
    }

    stored = {}
    for seed in SEEDS:
        # Verify exact config match between A and Z
        cfg_a = READ(model_path(seed, "A") / "config.json")
        cfg_z = READ(model_path(seed, "Z") / "config.json")
        compare(cfg_a, cfg_z)

        h_paid = load(seed, "H", "paid")
        h_counts = counts(h_paid)
        _, p_h, t_h = h_counts.sum(axis=0)
        floor = float(t_h / max(1, p_h))
        report["paid_dev_floors"][str(seed)] = {
            "precision_floor": floor,
            "precision_floor_pct": 100.0 * floor,
            "hard_default_paid_tp": int(t_h),
            "hard_default_paid_pred": int(p_h),
        }
        report["per_seed"][str(seed)] = {}

        for arm in arms:
            z_paid = load(seed, arm, "paid")
            z_test = load(seed, arm, "test")
            assert np.array_equal(h_paid["gold"], z_paid["gold"])
            if arm != "Z":
                verify_test(z_test, seed, arm)
            else:
                assert str(z_paid["checkpoint"]) == file_hash(model_path(seed, "Z") / "best.pt")
                assert str(z_test["checkpoint"]) == file_hash(model_path(seed, "Z") / "best.pt")

            offsets = select_offsets(
                z_paid["scores"], z_paid["correct"], z_paid["doc"], z_paid["gold"],
                paid_sample, np.array([floor]),
            )
            op = operating_points(z_paid["scores"], z_paid["correct"], int(z_paid["gold"].sum()), floor)
            for pol in ("f1", "floor"):
                assert offsets[pol][0] == op[RULES[pol]]["delta"], (seed, arm, pol)
            if arm != "Z":
                rel_key = str(model_path(seed, arm).relative_to(STUDY.parent))
                archived = ORIG["operating_points"][rel_key]
                for pol, rule_name in RULES.items():
                    assert op[rule_name]["delta"] == archived[rule_name]["delta"], (seed, arm, pol)

            arm_entry = {
                "checkpoint_sha256": str(z_test["checkpoint"]),
                "paid_cache_sha256": file_hash(cache_path(seed, arm, "paid")),
                "test_cache_sha256": file_hash(cache_path(seed, arm, "test")),
                "rules": {},
            }
            deltas = {"zero": 0.0, "f1": float(offsets["f1"][0]), "floor": float(offsets["floor"][0])}
            for rule, delta in deltas.items():
                res = eval_arm_at_delta(z_test, delta, flags, support, weights)
                stored[(seed, arm, rule)] = res
                dev_op = op[RULES[rule]]
                arm_entry["rules"][rule] = {
                    "delta": float(delta),
                    "dev_f1": 100.0 * float(dev_op["f1"]),
                    "dev_precision": 100.0 * float(dev_op["precision"]),
                    "dev_recall": 100.0 * float(dev_op["recall"]),
                    "test": res["point"],
                    "test_predicted_triples": res["predicted_triples"],
                    "test_true_positives": res["true_positives"],
                    "test_added_tp": res["added_tp"],
                }
            report["per_seed"][str(seed)][arm] = arm_entry

    # Aggregate 2-seed means and paired contrasts across all 3 rules
    metrics_list = ("f1", "precision", "recall", "revised_only_recall")
    for rule in ("zero", "f1", "floor"):
        report["summary_by_rule"][rule] = {}
        for arm in arms:
            means = {
                m: float(np.mean([stored[(s, arm, rule)]["point"][m] for s in SEEDS]))
                for m in metrics_list
            }
            means["predicted_triples"] = float(np.mean([stored[(s, arm, rule)]["predicted_triples"] for s in SEEDS]))
            means["dev_f1"] = float(np.mean([report["per_seed"][str(s)][arm]["rules"][rule]["dev_f1"] for s in SEEDS]))
            means["dev_precision"] = float(np.mean([report["per_seed"][str(s)][arm]["rules"][rule]["dev_precision"] for s in SEEDS]))
            report["summary_by_rule"][rule][arm] = means

        report["contrasts_by_rule"][rule] = {}
        for left, right in (("A", "Z"), ("Z", "H"), ("A", "H"), ("A", "B"), ("Z", "B")):
            pair_dict = {}
            for m in metrics_list:
                b_l = np.stack([stored[(s, left, rule)]["metrics_boot"][m] for s in SEEDS])
                b_r = np.stack([stored[(s, right, rule)]["metrics_boot"][m] for s in SEEDS])
                pair_dict[m] = boot_contrast(b_l, b_r)
            report["contrasts_by_rule"][rule][f"{left}-{right}"] = pair_dict

    out_path = STUDY / "ablation" / "m2_rules_report.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)

    print("=== M2 ABLATION SUMMARY (2-seed means, 500 sealed Re-DocRED test docs) ===")
    for rule in ("zero", "f1", "floor"):
        print(f"\n--- Rule: {rule} ---")
        for arm in arms:
            s = report["summary_by_rule"][rule][arm]
            print(f"  {arm} ({report['arms'][arm]:36s}): F1={s['f1']:.2f}  P={s['precision']:.2f}  R={s['recall']:.2f}  AddR={s['revised_only_recall']:.2f}  Preds={s['predicted_triples']:.1f}")
        for pair in ("A-Z", "Z-H", "A-H", "A-B", "Z-B"):
            c = report["contrasts_by_rule"][rule][pair]
            print(
                f"  [{pair}] dF1={c['f1']['delta']:+.2f} {c['f1']['ci_95']} (p={c['f1']['p_boot_str']}, seeds={c['f1']['per_seed']}) | "
                f"dP={c['precision']['delta']:+.2f} | dR={c['recall']['delta']:+.2f} | dAddR={c['revised_only_recall']['delta']:+.2f}"
            )
    print(f"\nSaved verified report to {out_path}")


if __name__ == "__main__":
    main()
