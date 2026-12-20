#!/usr/bin/env python3
"""Seed-averaged summary tables and paired bootstraps for sealed Re-DocRED & Re2-DocRED test.

CPU-only post-unseal aggregator. Reads ``runs/final_sealed_test/summary.json`` and
per-model ``test_predictions.json`` ONLY after authorized sealed evaluation has completed.
Groups frozen model checkpoints across seeds (``s1337, s2027``) into publication-ready
GitHub Markdown and LaTeX ``booktabs`` tables for:
  - Table 1A: RoBERTa-large Sealed Re-DocRED Test (0%, 5%, 10%, 100%)
  - Table 1B: BERT-base 10% SOTA Sealed Re-DocRED Test (baselines + ours + 100% oracles)
  - Table 1C: BERT-base Budget Curve Sealed Re-DocRED Test (0%, 5%, 10%, 20%, 100%)
  - Table 4:  Ablations on Sealed Re-DocRED Test (Loss family, Bayes-alpha, Soft vs nnDR)
  - Table 5:  Re2-DocRED (EACL 2026) Label-Version Sensitivity (test_re, test_gn, test_gn+sl)

Runs 10,000-resample paired document bootstraps across seeds (``seed=0``) on official
``test_revised.json`` (only after verifying ``summary.json`` exists and SHA-256 matches)
and writes ``runs/final_sealed_test/seed_averaged_tables.md``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import atomic_write, file_digest, read_json

SEED_RE = re.compile(r"(?:^|[/_-])s(\d+)(?:$|[/_-])")
BUDGET_SEED_RE = re.compile(r"^(b\d+)_s(\d+)$")


@dataclass
class SealedModelRecord:
    label: str
    checkpoint: str
    backbone: str      # "roberta_large" | "bert_base"
    suite: str         # e.g. "phase1_roberta_large", "phase1_budget_curve", ...
    budget: str        # "0%", "5%", "10%", "20%", "100%", or "unknown"
    arm: str           # canonical arm name within (backbone, budget)
    seed: int
    redocred: dict[str, Any]
    re2docred: dict[str, dict[str, Any]]
    preds_path: Path | None


@dataclass
class TestBootstrapCache:
    titles: list[str]
    gold_keys: set[tuple[str, int, int, str]]
    gold_counts: Counter
    resamples: np.ndarray
    _cache: dict[Path, np.ndarray] = field(default_factory=dict)

    def boot_f1(self, preds_path: Path) -> np.ndarray:
        if preds_path not in self._cache:
            preds = read_json(preds_path)
            keys = {
                (
                    p["title"],
                    p["h_idx"] if "h_idx" in p else p["h"],
                    p["t_idx"] if "t_idx" in p else p["t"],
                    p["r"],
                )
                for p in preds
            }
            totals = Counter(k[0] for k in keys)
            hits = Counter(k[0] for k in keys & self.gold_keys)
            counts = np.array(
                [(hits[t], self.gold_counts[t] + totals[t]) for t in self.titles],
                dtype=np.int64,
            )
            sums = self.resamples @ counts
            self._cache[preds_path] = 2.0 * sums[:, 0] / np.maximum(sums[:, 1], 1)
        return self._cache[preds_path]


def _find_test_preds(sealed_dir: Path, label: str) -> Path | None:
    candidates = [
        sealed_dir / "models" / label / "test_predictions.json",
        sealed_dir / "models" / label / "redocred_test" / "test_predictions.json",
        sealed_dir / label / "redocred_test" / "test_predictions.json",
        sealed_dir / label / "test_predictions.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_model_identity(label: str, checkpoint: str) -> tuple[str, str, str, str, int]:
    """Infer (backbone, suite, budget, canonical_arm, seed) from checkpoint path or label."""
    parts = Path(checkpoint).parts if checkpoint else ()
    suite = "unknown"
    seed = -1
    arm = label
    backbone = "roberta_large" if ("roberta" in checkpoint.lower() or "roberta" in label.lower()) else "bert_base"
    budget = "10%"

    # Prefer exact directory layout from checkpoint path when present.
    known_suites = (
        "phase1_roberta_large",
        "phase0_bert_base_b10",
        "phase0_audit_dr",
        "phase0_atgl_controls",
        "phase1_bert_baselines",
        "phase1_budget_curve",
        "phase1_active_audit",
    )
    for idx, part in enumerate(parts):
        if part in known_suites and idx + 2 < len(parts):
            suite = part
            sub = parts[idx + 1]
            arm = parts[idx + 2]
            if suite == "phase1_roberta_large":
                backbone = "roberta_large"
                m = re.match(r"^s(\d+)$", sub)
                if m:
                    seed = int(m.group(1))
                if arm == "atlop_orig":
                    budget = "0%"
                elif arm.startswith("atlop_oracle"):
                    budget = "100%"
                elif arm.startswith("b05_"):
                    budget = "5%"
                elif arm.startswith("b10_"):
                    budget = "10%"
                elif arm.startswith("b20_"):
                    budget = "20%"
            elif suite == "phase1_budget_curve":
                backbone = "bert_base"
                m = BUDGET_SEED_RE.match(sub)
                if m:
                    btag, seed = m.group(1), int(m.group(2))
                    budget = f"{int(btag[1:])}%"
                    arm = f"{btag}_{arm}"
            elif suite == "phase1_active_audit":
                backbone = "bert_base"
                m = re.match(r"^(active_ht|doremi)_(b\d+)_s(\d+)$", sub)
                if m:
                    policy, btag, seed = m.group(1), m.group(2), int(m.group(3))
                    budget = f"{int(btag[1:])}%"
                    arm = f"{policy}_{btag}_{arm}"
            else:
                backbone = "bert_base"
                m = re.match(r"^s(\d+)$", sub)
                if m:
                    seed = int(m.group(1))
                if arm == "atlop_orig":
                    budget = "0%"
                elif arm.startswith("atlop_oracle"):
                    budget = "100%"
                else:
                    budget = "10%"
            return backbone, suite, budget, arm, seed

    # Fallback: parse from label string directly.
    sm = SEED_RE.search(label)
    if sm:
        seed = int(sm.group(1))
        arm = re.sub(r"[_-]?s\d+$", "", label)
        arm = re.sub(r"^(?:roberta(?:_large)?|bert(?:_base)?)[_-]+", "", arm)
    if "atlop_orig" in arm:
        budget = "0%"
    elif "atlop_oracle" in arm:
        budget = "100%"
    elif "b05" in arm:
        budget = "5%"
    elif "b20" in arm:
        budget = "20%"
    elif "b10" in arm:
        budget = "10%"
    return backbone, suite, budget, arm, seed


def load_sealed_records(sealed_dir: Path, summary: dict[str, Any]) -> list[SealedModelRecord]:
    models_dict = summary.get("models")
    if not isinstance(models_dict, dict) or not models_dict:
        raise ValueError("summary.json contains no 'models' entries.")
    records: list[SealedModelRecord] = []
    for label, entry in models_dict.items():
        if not isinstance(entry, dict) or "redocred_test" not in entry:
            continue
        ckpt = str(entry.get("checkpoint") or "")
        backbone, suite, budget, arm, seed = _parse_model_identity(label, ckpt)
        records.append(
            SealedModelRecord(
                label=label,
                checkpoint=ckpt,
                backbone=backbone,
                suite=suite,
                budget=budget,
                arm=arm,
                seed=seed,
                redocred=entry["redocred_test"],
                re2docred=entry.get("re2docred") or {},
                preds_path=_find_test_preds(sealed_dir, label),
            )
        )
    return records


def build_test_bootstrap_cache(
    gold_path: Path,
    expected_sha256: str | None,
    n_resamples: int,
    seed: int,
) -> TestBootstrapCache | None:
    if not gold_path.is_file():
        return None
    if expected_sha256:
        actual = file_digest(gold_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Gold test SHA-256 mismatch for {gold_path}: "
                f"expected {expected_sha256}, got {actual}"
            )
    gold_docs = read_json(gold_path)
    titles = [doc["title"] for doc in gold_docs]
    gold_keys = {
        (doc["title"], lbl["h"], lbl["t"], lbl["r"])
        for doc in gold_docs
        for lbl in doc["labels"]
    }
    gold_counts = Counter(k[0] for k in gold_keys)
    rng = np.random.default_rng(seed)
    resamples = rng.multinomial(
        len(titles), np.full(len(titles), 1.0 / len(titles)), size=n_resamples
    )
    return TestBootstrapCache(
        titles=titles,
        gold_keys=gold_keys,
        gold_counts=gold_counts,
        resamples=resamples,
    )


def _fmt_mean_sd(
    values: list[float | None],
    *,
    scale: float = 100.0,
    decimals: int = 2,
    latex: bool = False,
) -> str:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return "--" if latex else "—"
    arr = np.asarray(clean, dtype=np.float64) * scale
    mean = float(np.mean(arr))
    if len(arr) >= 2:
        sd = float(np.std(arr, ddof=1))
        if latex:
            return f"${mean:.{decimals}f} \\pm {sd:.{decimals}f}$"
        return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"
    return f"{mean:.{decimals}f}"


def _fmt_int_mean(values: list[int | None]) -> str:
    clean = [int(v) for v in values if v is not None]
    if not clean:
        return "—"
    return f"{int(round(float(np.mean(clean)))):,}"


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def paired_seed_bootstrap(
    recs_a: dict[int, SealedModelRecord],
    recs_b: dict[int, SealedModelRecord],
    bcache: TestBootstrapCache | None,
) -> dict[str, Any] | None:
    if bcache is None:
        return None
    shared = sorted(set(recs_a) & set(recs_b))
    valid = [
        s
        for s in shared
        if recs_a[s].preds_path is not None and recs_b[s].preds_path is not None
    ]
    if not valid:
        return None

    per_seed_deltas: dict[int, float] = {}
    boot_diffs = []
    for s in valid:
        fa = float(recs_a[s].redocred["f1"])
        fb = float(recs_b[s].redocred["f1"])
        per_seed_deltas[s] = 100.0 * (fa - fb)
        ba = bcache.boot_f1(recs_a[s].preds_path)
        bb = bcache.boot_f1(recs_b[s].preds_path)
        boot_diffs.append(100.0 * (ba - bb))

    mean_boot = np.mean(boot_diffs, axis=0)
    mean_delta = float(np.mean(list(per_seed_deltas.values())))
    ci_low, ci_high = np.quantile(mean_boot, [0.025, 0.975])
    p_le = float(np.mean(mean_boot <= 0.0))
    p_ge = float(np.mean(mean_boot >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    if ci_low > 0.0:
        verdict = "SIG ABOVE"
    elif ci_high < 0.0:
        verdict = "SIG BELOW"
    else:
        verdict = "Inconclusive"
    return {
        "seeds": valid,
        "per_seed_deltas": per_seed_deltas,
        "mean_delta": mean_delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_two_sided": p_two_sided,
        "verdict": verdict,
        "gap_upper_95": float(np.quantile(-mean_boot, 0.95)),
    }


def render_md_redocred_table(
    rows: list[tuple[str, str, list[SealedModelRecord]]],
    *,
    show_budget: bool = True,
) -> list[str]:
    headers = ["Method"]
    align = ["---"]
    if show_budget:
        headers.append("Budget")
        align.append("---:")
    headers.extend(
        ["Seeds", "F1", "Ign-F1", "Prec", "Rec", "Inter-F1", "Tail50", "RevRec", "Preds"]
    )
    align.extend(["---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    for display_name, budget_str, recs in rows:
        recs_s = sorted(recs, key=lambda r: r.seed)
        seeds_str = f"{len(recs_s)} ({','.join(str(r.seed) for r in recs_s)})"
        cols = [display_name]
        if show_budget:
            cols.append(budget_str)
        cols.extend(
            [
                seeds_str,
                f"**{_fmt_mean_sd([r.redocred.get('f1') for r in recs_s])}**",
                _fmt_mean_sd([r.redocred.get("ign_f1_orig") for r in recs_s]),
                _fmt_mean_sd([r.redocred.get("precision") for r in recs_s]),
                _fmt_mean_sd([r.redocred.get("recall") for r in recs_s]),
                _fmt_mean_sd([r.redocred.get("inter_f1") for r in recs_s]),
                _fmt_mean_sd([r.redocred.get("long_tail_bottom50_f1") for r in recs_s]),
                _fmt_mean_sd([r.redocred.get("revised_only_recall") for r in recs_s]),
                _fmt_int_mean([r.redocred.get("num_predictions") for r in recs_s]),
            ]
        )
        lines.append("| " + " | ".join(cols) + " |")
    return lines


def render_latex_redocred_table(
    caption: str,
    label_id: str,
    rows: list[tuple[str, str, list[SealedModelRecord]]],
    *,
    show_budget: bool = True,
) -> list[str]:
    col_names = ["Method"]
    col_spec = "l"
    if show_budget:
        col_names.append("Budget")
        col_spec += "c"
    col_names.extend(["F1", "Ign-F1", "P", "R", "Inter-F1", "Tail50", "RevRec"])
    col_spec += "ccccccc"

    best_f1 = max(
        (
            float(np.mean([r.redocred["f1"] for r in recs]))
            for name, bstr, recs in rows
            if recs and "oracle" not in name.lower() and bstr != "100%"
        ),
        default=-1.0,
    )
    lines = [
        "```latex",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label_id}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(col_names) + r" \\",
        r"\midrule",
    ]
    for display_name, budget_str, recs in rows:
        recs_s = sorted(recs, key=lambda r: r.seed)
        mean_f1 = float(np.mean([r.redocred["f1"] for r in recs_s]))
        f1_cell = _fmt_mean_sd([r.redocred.get("f1") for r in recs_s], latex=True)
        if (
            "oracle" not in display_name.lower()
            and budget_str != "100%"
            and abs(mean_f1 - best_f1) < 1e-12
        ):
            f1_cell = f"$\\mathbf{{{f1_cell.strip('$')}}}$"
        cells = [_latex_escape(display_name)]
        if show_budget:
            cells.append(_latex_escape(budget_str))
        cells.extend(
            [
                f1_cell,
                _fmt_mean_sd([r.redocred.get("ign_f1_orig") for r in recs_s], latex=True),
                _fmt_mean_sd([r.redocred.get("precision") for r in recs_s], latex=True),
                _fmt_mean_sd([r.redocred.get("recall") for r in recs_s], latex=True),
                _fmt_mean_sd([r.redocred.get("inter_f1") for r in recs_s], latex=True),
                _fmt_mean_sd([r.redocred.get("long_tail_bottom50_f1") for r in recs_s], latex=True),
                _fmt_mean_sd([r.redocred.get("revised_only_recall") for r in recs_s], latex=True),
            ]
        )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", "```"])
    return lines


def render_bootstrap_md(
    title: str,
    comparisons: list[tuple[str, dict[int, SealedModelRecord], str, dict[int, SealedModelRecord]]],
    bcache: TestBootstrapCache | None,
    *,
    n_resamples: int,
) -> list[str]:
    rows = []
    for name_a, map_a, name_b, map_b in comparisons:
        res = paired_seed_bootstrap(map_a, map_b, bcache)
        if res is None:
            continue
        seed_str = ", ".join(f"s{s}: {res['per_seed_deltas'][s]:+.2f}" for s in res["seeds"])
        verdict = res["verdict"]
        if "oracle" in name_b.lower():
            ni = "NI PASS (<2.0)" if res["gap_upper_95"] < 2.0 else "NI FAIL"
            verdict = f"{verdict} | {ni} (U95 gap={res['gap_upper_95']:.2f})"
        rows.append(
            f"| {name_a} − {name_b} | {seed_str} | **{res['mean_delta']:+.2f}** | "
            f"[{res['ci_low']:+.2f}, {res['ci_high']:+.2f}] | {res['p_two_sided']:.4f} | {verdict} |"
        )
    if not rows:
        return []
    return [
        f"### {title} ({n_resamples:,}-resample paired document bootstrap)",
        "",
        "| Comparison | Per-seed Δ F1 | Mean Δ F1 | 95% CI | p (2-sided) | Verdict |",
        "| --- | --- | ---: | ---: | ---: | --- |",
        *rows,
        "",
    ]


def render_table5_re2(
    rows: list[tuple[str, str, list[SealedModelRecord]]],
    view_keys: list[tuple[str, str]],
) -> list[str]:
    if not rows or not view_keys:
        return []
    headers = ["Backbone", "Method", "Seeds", "Re-DocRED F1"]
    align = ["---", "---", "---:", "---:"]
    for _, vlabel in view_keys:
        headers.extend([f"{vlabel} F1", f"{vlabel} NewRec"])
        align.extend(["---:", "---:"])
    md_lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    latex_rows = []
    for bb_name, display_name, recs in rows:
        recs_s = sorted(recs, key=lambda r: r.seed)
        seeds_str = f"{len(recs_s)} ({','.join(str(r.seed) for r in recs_s)})"
        cols = [bb_name, display_name, seeds_str, _fmt_mean_sd([r.redocred.get("f1") for r in recs_s])]
        lcols = [_latex_escape(bb_name), _latex_escape(display_name), _fmt_mean_sd([r.redocred.get("f1") for r in recs_s], latex=True)]
        for vkey, _ in view_keys:
            vf1s = [r.re2docred.get(vkey, {}).get("f1") for r in recs_s]
            vnew = [r.re2docred.get(vkey, {}).get("newly_added_recall") for r in recs_s]
            cols.extend([f"**{_fmt_mean_sd(vf1s)}**", _fmt_mean_sd(vnew)])
            lcols.extend([_fmt_mean_sd(vf1s, latex=True), _fmt_mean_sd(vnew, latex=True)])
        md_lines.append("| " + " | ".join(cols) + " |")
        latex_rows.append(" & ".join(lcols) + r" \\")

    col_spec = "llc" + "cc" * len(view_keys)
    l_headers = ["Backbone", "Method", "Re-DocRED F1"]
    for _, vlabel in view_keys:
        l_headers.extend([f"{vlabel} F1", f"{vlabel} NewRec"])
    latex_lines = [
        "```latex",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Re$^2$-DocRED (EACL 2026) label-version sensitivity on frozen sealed test predictions (mean $\pm$ SD across seeds).}",
        r"\label{tab:sealed-re2docred}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(l_headers) + r" \\",
        r"\midrule",
        *latex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "```",
    ]
    return [*md_lines, "", *latex_lines, ""]


def summarize_sealed_test(
    sealed_dir: Path,
    gold_test_path: Path,
    output_path: Path,
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> str:
    summary_path = sealed_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(
            f"REFUSED: {summary_path} does not exist yet. "
            "Wait until authorized sealed evaluation completes before running this script."
        )

    summary = read_json(summary_path)
    records = load_sealed_records(sealed_dir, summary)

    # Index by (backbone, arm) -> {seed: SealedModelRecord}
    by_bb_arm: dict[tuple[str, str], dict[int, SealedModelRecord]] = defaultdict(dict)
    for rec in records:
        by_bb_arm[(rec.backbone, rec.arm)][rec.seed] = rec

    bcache = build_test_bootstrap_cache(
        gold_test_path,
        summary.get("redocred_test_sha256"),
        n_resamples=n_resamples,
        seed=seed,
    )

    lines: list[str] = [
        "# Sealed Re-DocRED & Re²-DocRED Test — Seed-Averaged Summary Tables",
        "",
        f"Source: `{summary_path}` ({len(records)} evaluated checkpoints, "
        f"`{summary.get('redocred_test_docs', '?')}` official test documents, "
        f"SHA-256 `{str(summary.get('redocred_test_sha256', ''))[:12]}...`). "
        f"All metrics are reported in percentage points as `mean ± sample SD` across seeds. "
        f"Paired document bootstraps use **{n_resamples:,} resamples** (`seed={seed}`).",
        "",
    ]

    used_keys: set[tuple[str, str]] = set()

    def pick_rows(
        specs: list[tuple[str, str, str, str]],
    ) -> list[tuple[str, str, list[SealedModelRecord]]]:
        out = []
        for bb, arm, display, bstr in specs:
            smap = by_bb_arm.get((bb, arm))
            if smap:
                used_keys.add((bb, arm))
                out.append((display, bstr, list(smap.values())))
        return out

    # ------------------------------------------------------------------
    # Table 1A: RoBERTa-large Sealed Re-DocRED Test (0%, 5%, 10%, 100%)
    # ------------------------------------------------------------------
    t1a_specs = [
        ("roberta_large", "atlop_orig", "ATLOP (Orig-only)", "0%"),
        ("roberta_large", "b05_finetune_atgl_a16.5", "Hard ATGL Finetune (α=16.5)", "5%"),
        ("roberta_large", "b05_soft_atgl_paired_a8.0", "Soft-ATGL Paired (Ours, α=8.0)", "5%"),
        ("roberta_large", "b10_finetune", "ATLoss Finetune", "10%"),
        ("roberta_large", "b10_finetune_atgl_a16.5", "Hard ATGL Finetune (α=16.5)", "10%"),
        ("roberta_large", "b10_soft_atgl_paired_a8.0", "Soft-ATGL Paired (Ours, α=8.0)", "10%"),
        ("roberta_large", "b10_soft_atgl_paired_a6.0", "Soft-ATGL Paired (α=6.0)", "10%"),
        ("roberta_large", "atlop_oracle", "ATLOP Oracle (ATLoss)", "100%"),
        ("roberta_large", "atlop_oracle_atgl", "ATLOP Oracle (ATGL α=16.5)", "100%"),
    ]
    t1a_rows = pick_rows(t1a_specs)
    if t1a_rows:
        lines.append("## Table 1A: RoBERTa-large Sealed Re-DocRED Test (0%, 5%, 10%, 100%)")
        lines.append("")
        lines.extend(render_md_redocred_table(t1a_rows, show_budget=True))
        lines.append("")
        t1a_comps = []
        rob_ours10 = by_bb_arm.get(("roberta_large", "b10_soft_atgl_paired_a8.0"))
        if rob_ours10:
            for comp_arm, comp_lbl in (
                ("b10_finetune_atgl_a16.5", "RoBERTa 10% Hard ATGL (α=16.5)"),
                ("b10_finetune", "RoBERTa 10% ATLoss Finetune"),
                ("b10_soft_atgl_paired_a6.0", "RoBERTa 10% Soft-ATGL (α=6.0)"),
                ("atlop_oracle", "RoBERTa 100% ATLoss Oracle"),
                ("atlop_oracle_atgl", "RoBERTa 100% ATGL Oracle"),
            ):
                if ("roberta_large", comp_arm) in by_bb_arm:
                    t1a_comps.append(
                        ("RoBERTa 10% Soft-ATGL (α=8.0)", rob_ours10, comp_lbl, by_bb_arm[("roberta_large", comp_arm)])
                    )
        if (
            ("roberta_large", "b05_soft_atgl_paired_a8.0") in by_bb_arm
            and ("roberta_large", "b05_finetune_atgl_a16.5") in by_bb_arm
        ):
            t1a_comps.append(
                (
                    "RoBERTa 5% Soft-ATGL (α=8.0)",
                    by_bb_arm[("roberta_large", "b05_soft_atgl_paired_a8.0")],
                    "RoBERTa 5% Hard ATGL (α=16.5)",
                    by_bb_arm[("roberta_large", "b05_finetune_atgl_a16.5")],
                )
            )
        lines.extend(render_bootstrap_md("Table 1A Paired Bootstrap", t1a_comps, bcache, n_resamples=n_resamples))
        lines.extend(
            render_latex_redocred_table(
                r"RoBERTa-large sealed Re-DocRED test results (mean $\pm$ SD across seeds).",
                "tab:sealed-roberta",
                t1a_rows,
                show_budget=True,
            )
        )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 1B: BERT-base 10% SOTA Sealed Re-DocRED Test
    # ------------------------------------------------------------------
    t1b_specs = [
        ("bert_base", "atlop_orig", "ATLOP (Orig-only)", "0%"),
        ("bert_base", "direct_mix", "Direct Mix (10% Rev + 90% Orig)", "10%"),
        ("bert_base", "oversample_downweight", "Oversample + Downweight", "10%"),
        ("bert_base", "finetune", "ATLoss Finetune", "10%"),
        ("bert_base", "pa_fn", "PA-FN (Prior-Adjusted FN)", "10%"),
        ("bert_base", "ssr_pu", "SSR-PU (Warm-start)", "10%"),
        ("bert_base", "ssr_pu_scratch", "SSR-PU (From Scratch)", "10%"),
        ("bert_base", "paired_forward", "Paired Forward-Correction", "10%"),
        ("bert_base", "p3m", "P3M", "10%"),
        ("bert_base", "cast", "CAST", "10%"),
        ("bert_base", "logicst", "LogicST", "10%"),
        ("bert_base", "finetune_atgl_a16.5", "Hard ATGL Finetune (α=16.5)", "10%"),
        ("bert_base", "soft_atgl_paired_a8.0", "Soft-ATGL Paired (Ours, α=8.0)", "10%"),
        ("bert_base", "atlop_oracle", "ATLOP Oracle (ATLoss)", "100%"),
        ("bert_base", "atlop_oracle_atgl", "ATLOP Oracle (ATGL α=16.5)", "100%"),
    ]
    t1b_rows = pick_rows(t1b_specs)
    if t1b_rows:
        lines.append("## Table 1B: BERT-base 10% SOTA Sealed Re-DocRED Test")
        lines.append("")
        lines.extend(render_md_redocred_table(t1b_rows, show_budget=True))
        lines.append("")
        t1b_comps = []
        bert_ours = by_bb_arm.get(("bert_base", "soft_atgl_paired_a8.0"))
        if bert_ours:
            for comp_arm, comp_lbl in (
                ("finetune_atgl_a16.5", "Hard ATGL Finetune (α=16.5)"),
                ("finetune", "ATLoss Finetune"),
                ("paired_forward", "Paired Forward"),
                ("p3m", "P3M"),
                ("cast", "CAST"),
                ("logicst", "LogicST"),
                ("pa_fn", "PA-FN"),
                ("ssr_pu_scratch", "SSR-PU (Scratch)"),
                ("atlop_oracle", "100% ATLoss Oracle"),
                ("atlop_oracle_atgl", "100% ATGL Oracle"),
            ):
                if ("bert_base", comp_arm) in by_bb_arm:
                    t1b_comps.append(
                        ("BERT 10% Soft-ATGL (α=8.0)", bert_ours, comp_lbl, by_bb_arm[("bert_base", comp_arm)])
                    )
        lines.extend(render_bootstrap_md("Table 1B Paired Bootstrap", t1b_comps, bcache, n_resamples=n_resamples))
        lines.extend(
            render_latex_redocred_table(
                r"BERT-base 10\% audit budget SOTA comparison on sealed Re-DocRED test (mean $\pm$ SD across seeds).",
                "tab:sealed-bert-b10",
                t1b_rows,
                show_budget=True,
            )
        )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 1C: BERT-base Budget Curve Sealed Re-DocRED Test (0/5/10/20/100%)
    # ------------------------------------------------------------------
    t1c_specs = [
        ("bert_base", "atlop_orig", "ATLOP (Orig-only)", "0%"),
        ("bert_base", "b05_finetune", "ATLoss Finetune", "5%"),
        ("bert_base", "b05_finetune_atgl", "Hard ATGL Finetune (α=16.5)", "5%"),
        ("bert_base", "b05_soft_atgl_paired", "Soft-ATGL Paired (Ours, α=8.0)", "5%"),
        ("bert_base", "finetune", "ATLoss Finetune", "10%"),
        ("bert_base", "finetune_atgl_a16.5", "Hard ATGL Finetune (α=16.5)", "10%"),
        ("bert_base", "soft_atgl_paired_a8.0", "Soft-ATGL Paired (Ours, α=8.0)", "10%"),
        ("bert_base", "b20_finetune", "ATLoss Finetune", "20%"),
        ("bert_base", "b20_finetune_atgl", "Hard ATGL Finetune (α=16.5)", "20%"),
        ("bert_base", "b20_soft_atgl_paired", "Soft-ATGL Paired (Ours, α=8.0)", "20%"),
        ("bert_base", "atlop_oracle", "ATLOP Oracle (ATLoss)", "100%"),
        ("bert_base", "atlop_oracle_atgl", "ATLOP Oracle (ATGL α=16.5)", "100%"),
    ]
    t1c_rows = pick_rows(t1c_specs)
    if t1c_rows:
        lines.append("## Table 1C: BERT-base Budget Curve Sealed Re-DocRED Test (0%, 5%, 10%, 20%, 100%)")
        lines.append("")
        lines.extend(render_md_redocred_table(t1c_rows, show_budget=True))
        lines.append("")
        t1c_comps = []
        for btag, ours_arm, hard_arm, ft_arm in (
            ("5%", "b05_soft_atgl_paired", "b05_finetune_atgl", "b05_finetune"),
            ("10%", "soft_atgl_paired_a8.0", "finetune_atgl_a16.5", "finetune"),
            ("20%", "b20_soft_atgl_paired", "b20_finetune_atgl", "b20_finetune"),
        ):
            if ("bert_base", ours_arm) in by_bb_arm:
                om = by_bb_arm[("bert_base", ours_arm)]
                if ("bert_base", hard_arm) in by_bb_arm:
                    t1c_comps.append(
                        (f"{btag} Soft-ATGL", om, f"{btag} Hard ATGL", by_bb_arm[("bert_base", hard_arm)])
                    )
                if ("bert_base", ft_arm) in by_bb_arm:
                    t1c_comps.append(
                        (f"{btag} Soft-ATGL", om, f"{btag} ATLoss Finetune", by_bb_arm[("bert_base", ft_arm)])
                    )
        lines.extend(render_bootstrap_md("Table 1C Budget Curve Paired Bootstrap", t1c_comps, bcache, n_resamples=n_resamples))
        lines.extend(
            render_latex_redocred_table(
                r"BERT-base audit budget-efficiency curve on sealed Re-DocRED test (mean $\pm$ SD across seeds).",
                "tab:sealed-budget-curve",
                t1c_rows,
                show_budget=True,
            )
        )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 4: Ablations on Sealed Re-DocRED Test
    # ------------------------------------------------------------------
    t4_specs = [
        # Loss family: ATLoss vs ATGL
        ("bert_base", "finetune", "[Loss Family] ATLoss Finetune", "10%"),
        ("bert_base", "soft_atloss_paired", "[Loss Family] Convex Soft-ATLoss Paired", "10%"),
        ("bert_base", "nndr_atloss", "[Loss Family] nnDR-ATLoss", "10%"),
        ("bert_base", "dr_atloss", "[Loss Family] Unbounded DR-ATLoss", "10%"),
        ("bert_base", "soft_atloss", "[Loss Family] Unbounded Soft-ATLoss", "10%"),
        # Bayes-alpha calibration: 4.0 / 8.0 / 16.5
        ("bert_base", "finetune_atgl_a4.0", "[Bayes-α] Hard ATGL Finetune (α=4.0)", "10%"),
        ("bert_base", "soft_atgl_paired_a4.0", "[Bayes-α] Soft-ATGL Paired (α=4.0)", "10%"),
        ("bert_base", "finetune_atgl_a8.0", "[Bayes-α] Hard ATGL Finetune (α=8.0)", "10%"),
        ("bert_base", "soft_atgl_paired_a8.0", "[Bayes-α] Soft-ATGL Paired (α=8.0, Ours)", "10%"),
        ("bert_base", "finetune_atgl_a16.5", "[Bayes-α] Hard ATGL Finetune (α=16.5)", "10%"),
        ("bert_base", "soft_atgl_paired_a16.5", "[Bayes-α] Soft-ATGL Paired (α=16.5)", "10%"),
        # Convex Soft-ATGL vs nnDR-ATGL
        ("bert_base", "nndr_atgl", "[Risk Family] nnDR-ATGL (α=8.0)", "10%"),
    ]
    t4_rows = pick_rows(t4_specs)
    if t4_rows:
        lines.append("## Table 4: Ablations on Sealed Re-DocRED Test (Loss Family, Bayes-α, Convex Soft-ATGL vs nnDR-ATGL)")
        lines.append("")
        lines.extend(render_md_redocred_table(t4_rows, show_budget=False))
        lines.append("")
        t4_comps = []
        bert_ours = by_bb_arm.get(("bert_base", "soft_atgl_paired_a8.0"))
        if bert_ours:
            for comp_arm, comp_lbl in (
                ("soft_atloss_paired", "Soft-ATLoss Paired"),
                ("nndr_atgl", "nnDR-ATGL"),
                ("nndr_atloss", "nnDR-ATLoss"),
                ("finetune_atgl_a8.0", "Hard ATGL (α=8.0)"),
                ("finetune_atgl_a16.5", "Hard ATGL (α=16.5)"),
                ("soft_atgl_paired_a4.0", "Soft-ATGL (α=4.0)"),
                ("soft_atgl_paired_a16.5", "Soft-ATGL (α=16.5)"),
            ):
                if ("bert_base", comp_arm) in by_bb_arm:
                    t4_comps.append(
                        ("Soft-ATGL Paired (α=8.0)", bert_ours, comp_lbl, by_bb_arm[("bert_base", comp_arm)])
                    )
        for alpha in ("4.0", "16.5"):
            sa, ha = f"soft_atgl_paired_a{alpha}", f"finetune_atgl_a{alpha}"
            if ("bert_base", sa) in by_bb_arm and ("bert_base", ha) in by_bb_arm:
                t4_comps.append(
                    (f"Soft-ATGL (α={alpha})", by_bb_arm[("bert_base", sa)], f"Hard ATGL (α={alpha})", by_bb_arm[("bert_base", ha)])
                )
        lines.extend(render_bootstrap_md("Table 4 Ablation Paired Bootstrap", t4_comps, bcache, n_resamples=n_resamples))
        lines.extend(
            render_latex_redocred_table(
                r"Ablations on sealed Re-DocRED test (BERT-base, 10\% budget, mean $\pm$ SD across seeds).",
                "tab:sealed-ablations",
                t4_rows,
                show_budget=False,
            )
        )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 5: Re2-DocRED (EACL 2026) Label-Version Sensitivity
    # ------------------------------------------------------------------
    re2_view_specs = [
        ("re2docred_test_re", "test_re"),
        ("re2docred_test_gn", "test_gn"),
        ("re2docred_test_gn_sl", "test_gn+sl"),
    ]
    available_views = [
        (vk, vl)
        for vk, vl in re2_view_specs
        if any(vk in rec.re2docred for rec in records)
    ]
    t5_specs = [
        ("BERT-base", "bert_base", "atlop_orig", "ATLOP (0% Orig)"),
        ("BERT-base", "bert_base", "finetune", "ATLoss Finetune (10%)"),
        ("BERT-base", "bert_base", "finetune_atgl_a16.5", "Hard ATGL (10%, α=16.5)"),
        ("BERT-base", "bert_base", "paired_forward", "Paired Forward (10%)"),
        ("BERT-base", "bert_base", "p3m", "P3M (10%)"),
        ("BERT-base", "bert_base", "soft_atgl_paired_a8.0", "Soft-ATGL Paired (10%, Ours)"),
        ("BERT-base", "bert_base", "atlop_oracle", "ATLOP Oracle (100%, ATLoss)"),
        ("BERT-base", "bert_base", "atlop_oracle_atgl", "ATLOP Oracle (100%, ATGL)"),
        ("RoBERTa-large", "roberta_large", "atlop_orig", "ATLOP (0% Orig)"),
        ("RoBERTa-large", "roberta_large", "b05_finetune_atgl_a16.5", "Hard ATGL (5%, α=16.5)"),
        ("RoBERTa-large", "roberta_large", "b05_soft_atgl_paired_a8.0", "Soft-ATGL Paired (5%, Ours)"),
        ("RoBERTa-large", "roberta_large", "b10_finetune", "ATLoss Finetune (10%)"),
        ("RoBERTa-large", "roberta_large", "b10_finetune_atgl_a16.5", "Hard ATGL (10%, α=16.5)"),
        ("RoBERTa-large", "roberta_large", "b10_soft_atgl_paired_a8.0", "Soft-ATGL Paired (10%, Ours)"),
        ("RoBERTa-large", "roberta_large", "b10_soft_atgl_paired_a6.0", "Soft-ATGL Paired (10%, α=6.0)"),
        ("RoBERTa-large", "roberta_large", "atlop_oracle", "ATLOP Oracle (100%, ATLoss)"),
        ("RoBERTa-large", "roberta_large", "atlop_oracle_atgl", "ATLOP Oracle (100%, ATGL)"),
    ]
    t5_rows = []
    for bb_lbl, bb, arm, display in t5_specs:
        smap = by_bb_arm.get((bb, arm))
        if smap:
            t5_rows.append((bb_lbl, display, list(smap.values())))
    if t5_rows and available_views:
        lines.append("## Table 5: Re²-DocRED (EACL 2026) Label-Version Sensitivity (`test_re`, `test_gn`, `test_gn+sl`)")
        lines.append("")
        lines.extend(render_table5_re2(t5_rows, available_views))

    # ------------------------------------------------------------------
    # Appendix: Any Additional Grouped Arms Not Included Above
    # ------------------------------------------------------------------
    extra_keys = sorted(k for k in by_bb_arm if k not in used_keys)
    if extra_keys:
        extra_rows = [
            (f"{bb}/{arm}", next(iter(by_bb_arm[(bb, arm)].values())).budget, list(by_bb_arm[(bb, arm)].values()))
            for bb, arm in extra_keys
        ]
        lines.append("## Additional Evaluated Arms")
        lines.append("")
        lines.extend(render_md_redocred_table(extra_rows, show_budget=True))
        lines.append("")

    report = "\n".join(lines).rstrip() + "\n"
    atomic_write(output_path, lambda stream: stream.write(report))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sealed-dir",
        type=Path,
        default=ROOT / "runs" / "final_sealed_test",
        help="Directory containing summary.json and per-model test predictions.",
    )
    parser.add_argument(
        "--gold-test",
        type=Path,
        default=ROOT / "data" / "raw" / "redocred" / "test_revised.json",
        help="Official Re-DocRED test_revised.json (opened ONLY after summary.json exists).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output Markdown path (defaults to <sealed-dir>/seed_averaged_tables.md).",
    )
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.n_resamples < 1:
        parser.error("--n-resamples must be positive")
    out_path = args.output or (args.sealed_dir / "seed_averaged_tables.md")
    report = summarize_sealed_test(
        args.sealed_dir,
        args.gold_test,
        out_path,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    print(f"Wrote {out_path} ({len(report.splitlines())} lines)")


if __name__ == "__main__":
    main()
