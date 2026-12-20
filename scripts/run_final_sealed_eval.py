#!/usr/bin/env python3
"""Authorized one-shot evaluator for sealed Re-DocRED and Re2-DocRED test sets.

SAFETY GATE: This script strictly refuses to run unless the caller explicitly
passes ``--confirm-frozen-unseal``. Without that flag, it exits immediately with
a non-zero status code without opening, stating, or reading any sealed test file.

When authorized after all models and hyperparameters are frozen, it evaluates
the supplied checkpoints on:
  1. Official Re-DocRED sealed test (``data/raw/redocred/test_revised.json``),
     SHA-256 verified against ``data/processed/test_sealed_meta.json``.
  2. Re2-DocRED sealed test views (``re2docred_test_re.json``,
     ``re2docred_test_gn.json`` / ``test_gn.json``, and
     ``re2docred_test_gn+sl.json`` / ``test_gn+sl.json``), rescoring the exact
     same frozen test predictions on the mutually projectable entity-relation
     space.

Outputs predictions, official metrics, and 10,000-resample paired document
bootstrap tables into ``runs/final_sealed_test/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RE2_VIEW_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("re2docred_test_re", ("re2docred_test_re.json",)),
    ("re2docred_test_gn", ("re2docred_test_gn.json", "test_gn.json")),
    ("re2docred_test_gn_sl", ("re2docred_test_gn+sl.json", "test_gn+sl.json")),
)


def parse_checkpoint_specs(
    cli_specs: list[str], manifest_json: Path | None
) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    if manifest_json is not None:
        import json

        raw = json.loads(manifest_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for label, p in raw.items():
                specs.append((str(label), Path(p)))
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    specs.append((str(item["label"]), Path(item["checkpoint"])))
                else:
                    p = Path(item)
                    specs.append((p.parent.name, p))
        else:
            raise ValueError("Checkpoint manifest JSON must be an object or list")

    for raw_spec in cli_specs:
        if "=" in raw_spec:
            label, path_str = raw_spec.split("=", 1)
            specs.append((label.strip(), Path(path_str.strip())))
        else:
            p = Path(raw_spec.strip())
            label = f"{p.parent.parent.name}_{p.parent.name}" if p.parent.parent.name else p.parent.name
            specs.append((label, p))

    seen: set[str] = set()
    for label, _ in specs:
        if not label or label in seen:
            raise ValueError(f"Duplicate or empty checkpoint label: {label!r}")
        seen.add(label)
    return specs


def resolve_re2_views(re2_dir: Path | None) -> list[tuple[str, Path]]:
    search_dirs = []
    if re2_dir is not None:
        search_dirs.append(re2_dir)
    else:
        search_dirs.extend(
            [
                ROOT / "data" / "external" / "re2_docred",
                ROOT / "data" / "external" / "re2docred",
            ]
        )

    resolved: list[tuple[str, Path]] = []
    for base in search_dirs:
        if not base.is_dir():
            continue
        for view_name, filenames in RE2_VIEW_CANDIDATES:
            for fname in filenames:
                cand = base / fname
                if cand.is_file():
                    resolved.append((view_name, cand))
                    break
        if resolved:
            break
    return resolved


def load_frozen_model(ckpt_path: Path, rel2id: dict[str, int], device: str, bf16: bool):
    import torch
    from transformers import AutoTokenizer
    from src.baseline_runners import new_atlop_model, new_p3m_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if cfg.get("rel2id") != rel2id:
        raise ValueError(f"Checkpoint {ckpt_path} uses a different rel2id mapping")

    eval_args = SimpleNamespace(
        model_name_or_path=cfg["model_name_or_path"],
        max_seq_length=cfg["max_seq_length"],
        variant=cfg.get("variant", "finetune"),
        max_pred_per_pair=cfg.get("max_pred_per_pair", 4),
        emb_size=cfg.get("emb_size", 768),
        block_size=cfg.get("block_size", 64),
        dropout_rate=cfg.get("dropout_rate", 0.2),
        grad_checkpointing=False,
        device=device,
        bf16=bf16,
    )
    local_only = Path(eval_args.model_name_or_path).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        eval_args.model_name_or_path, local_files_only=local_only
    )
    model = (
        new_p3m_model(eval_args, rel2id)
        if eval_args.variant == "p3m"
        else new_atlop_model(eval_args, rel2id)
    )
    model.load_state_dict(ckpt["model"])
    del ckpt
    return model, tokenizer, eval_args, cfg


def align_re2_view(
    redocred_test_docs: list[dict[str, Any]],
    re2_docs: list[dict[str, Any]],
    rel2id: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, dict[int, int]], dict[str, Any]]:
    """Align Re2-DocRED test documents onto Re-DocRED test via exact text & cluster bijection."""
    from scripts.prepare import text_sha256

    redoc_by_hash = {text_sha256(doc["sents"]): doc for doc in redocred_test_docs}
    redoc_by_title = {doc["title"]: doc for doc in redocred_test_docs}

    aligned_gold: list[dict[str, Any]] = []
    # Map redocred title -> {redocred entity idx -> re2 entity idx}
    entity_maps: dict[str, dict[int, int]] = {}
    title_to_re2_title: dict[str, str] = {}

    total_re2_gold = 0
    projected_re2_gold = 0
    matched_docs = 0

    def _safe_cluster_signatures(doc: dict[str, Any]) -> list[tuple]:
        sigs = []
        for idx, cluster in enumerate(doc.get("vertexSet", [])):
            spans = []
            for mention in cluster:
                pos = mention.get("pos") or ()
                sent_id = mention.get("sent_id")
                if sent_id is not None and len(pos) == 2:
                    spans.append((int(sent_id), int(pos[0]), int(pos[1])))
            if spans:
                sigs.append(tuple(sorted(set(spans))))
            else:
                # Non-extractive / global node without token span: mark unique so it never falsely aligns
                sigs.append(("__non_extractive__", idx))
        return sigs

    for re2_doc in re2_docs:
        re2_labels = re2_doc.get("labels", [])
        total_re2_gold += len(re2_labels)
        ref = redoc_by_hash.get(text_sha256(re2_doc["sents"])) or redoc_by_title.get(re2_doc["title"])
        if ref is None:
            continue

        ref_sigs = _safe_cluster_signatures(ref)
        re2_sigs = _safe_cluster_signatures(re2_doc)
        ref_sig_to_idx = {}
        for i, sig in enumerate(ref_sigs):
            if sig not in ref_sig_to_idx:
                ref_sig_to_idx[sig] = i
        re2_sig_to_idx = {}
        for j, sig in enumerate(re2_sigs):
            if sig not in re2_sig_to_idx:
                re2_sig_to_idx[sig] = j

        common_sigs = set(ref_sig_to_idx) & set(re2_sig_to_idx)
        if not common_sigs:
            continue

        matched_docs += 1
        ref_to_re2 = {ref_sig_to_idx[s]: re2_sig_to_idx[s] for s in common_sigs}
        re2_valid_idx = set(ref_to_re2.values())

        # Keep only gold labels whose head, tail, and relation lie in the mutually projectable space.
        filtered_labels = []
        seen_triples = set()
        for lbl in re2_labels:
            h, t, r = lbl["h"], lbl["t"], lbl["r"]
            if h in re2_valid_idx and t in re2_valid_idx and h != t and r in rel2id and r != "Na":
                key = (h, t, r)
                if key not in seen_triples:
                    seen_triples.add(key)
                    filtered_labels.append({"h": h, "t": t, "r": r})
        projected_re2_gold += len(filtered_labels)

        aligned_doc = {
            "title": ref["title"],
            "sents": re2_doc["sents"],
            "vertexSet": re2_doc["vertexSet"],
            "labels": filtered_labels,
        }
        aligned_gold.append(aligned_doc)
        entity_maps[ref["title"]] = ref_to_re2
        title_to_re2_title[ref["title"]] = re2_doc["title"]

    coverage = {
        "re2_total_docs": len(re2_docs),
        "matched_docs": matched_docs,
        "doc_coverage": matched_docs / len(re2_docs) if re2_docs else 0.0,
        "re2_total_gold_triples": total_re2_gold,
        "projected_gold_triples": projected_re2_gold,
        "gold_coverage": projected_re2_gold / total_re2_gold if total_re2_gold else 0.0,
    }
    return aligned_gold, entity_maps, coverage


def project_predictions_to_re2(
    frozen_preds: list[dict[str, Any]],
    entity_maps: dict[str, dict[int, int]],
    rel2id: dict[str, int],
) -> list[dict[str, Any]]:
    projected = []
    for pred in frozen_preds:
        title = pred["title"]
        emap = entity_maps.get(title)
        if emap is None:
            continue
        h = pred["h_idx"] if "h_idx" in pred else pred["h"]
        t = pred["t_idx"] if "t_idx" in pred else pred["t"]
        r = pred["r"]
        if h in emap and t in emap and r in rel2id and r != "Na":
            nh, nt = emap[h], emap[t]
            if nh != nt:
                item = {"title": title, "h_idx": nh, "t_idx": nt, "r": r}
                if "score" in pred:
                    item["score"] = pred["score"]
                projected.append(item)
    return projected


def compute_bootstrap_matrix(
    labels: list[str],
    preds_by_label: dict[str, list[dict[str, Any]]],
    gold_docs: list[dict[str, Any]],
    *,
    primary_label: str | None,
    n_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    from src.metrics import paired_bootstrap

    if len(labels) < 2:
        return []
    anchor = primary_label if primary_label in preds_by_label else labels[0]
    results = []
    for other in labels:
        if other == anchor:
            continue
        res = paired_bootstrap(
            preds_by_label[anchor],
            preds_by_label[other],
            gold_docs,
            n_resamples=n_resamples,
            seed=seed,
        )
        verdict = (
            "SIG ABOVE"
            if res["ci_low"] > 0
            else ("SIG BELOW" if res["ci_high"] < 0 else "Inconclusive")
        )
        results.append(
            {
                "a": anchor,
                "b": other,
                "delta_f1": res["delta_f1"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "verdict": verdict,
            }
        )
    return results


def run_sealed_evaluation(args: argparse.Namespace) -> None:
    import numpy as np
    from scripts.prepare import align_dev
    from src.data import load_rel2id
    from src.metrics import evaluate_comprehensive, official_score
    from src.train import atomic_write, digest, file_digest, read_json, save_json, score_predictions

    specs = parse_checkpoint_specs(args.checkpoints, args.manifest_json)
    if not specs:
        raise SystemExit("ERROR: Provide at least one checkpoint via --checkpoints or --manifest-json.")

    for label, ckpt_path in specs:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for {label!r}: {ckpt_path}")

    # Verify official sealed Re-DocRED test file against manifest hash.
    sealed_meta = read_json(args.data_dir / "test_sealed_meta.json")
    redocred_test_path = args.raw_dir / "redocred" / "test_revised.json"
    if file_digest(redocred_test_path) != sealed_meta["sha256"]:
        raise ValueError("Sealed Re-DocRED test_revised.json SHA-256 mismatch!")
    gold_test = read_json(redocred_test_path)
    if len(gold_test) != sealed_meta["doc_count"]:
        raise ValueError(
            f"Expected {sealed_meta['doc_count']} sealed test docs, got {len(gold_test)}"
        )

    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    orig_dev = read_json(args.raw_dir / "docred" / "dev.json")
    aligned_orig_test = align_dev(orig_dev, gold_test, rel2id)

    train_facts_orig = read_json(args.data_dir / "train_facts_orig.json")
    train_facts_distant = read_json(args.data_dir / "train_facts_distant.json")
    train_rel_freqs = read_json(args.data_dir / "manifest.json").get("train_relation_freqs")

    # Resolve Re2-DocRED views if available.
    re2_views_raw = resolve_re2_views(args.re2_dir)
    re2_views: dict[str, tuple[list[dict[str, Any]], dict[str, dict[int, int]], dict[str, Any], set[tuple[str, int, int, str]], str]] = {}
    redoc_gold_projected_base = {
        (doc["title"], lbl["h"], lbl["t"], lbl["r"])
        for doc in gold_test
        for lbl in doc["labels"]
    }
    for view_name, view_path in re2_views_raw:
        raw_docs = read_json(view_path)
        aligned_re2_gold, emaps, cov = align_re2_view(gold_test, raw_docs, rel2id)
        # Map Re-DocRED gold into Re2 entity indices to identify newly added facts.
        base_in_re2 = set()
        for title, h, t, r in redoc_gold_projected_base:
            emap = emaps.get(title)
            if emap and h in emap and t in emap:
                base_in_re2.add((title, emap[h], emap[t], r))
        re2_gold_set = {
            (doc["title"], lbl["h"], lbl["t"], lbl["r"])
            for doc in aligned_re2_gold
            for lbl in doc["labels"]
        }
        newly_added = re2_gold_set - base_in_re2
        cov["newly_added_triples"] = len(newly_added)
        re2_views[view_name] = (
            aligned_re2_gold,
            emaps,
            cov,
            newly_added,
            file_digest(view_path),
        )

    out_root: Path = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    summary_payload: dict[str, Any] = {
        "redocred_test_sha256": sealed_meta["sha256"],
        "redocred_test_docs": len(gold_test),
        "n_resamples": args.n_resamples,
        "bootstrap_seed": args.seed,
        "models": {},
        "re2_views": {v: info[2] for v, info in re2_views.items()},
        "bootstrap": {},
    }

    preds_redocred: dict[str, list[dict[str, Any]]] = {}
    preds_re2: dict[str, dict[str, list[dict[str, Any]]]] = {v: {} for v in re2_views}

    for label, ckpt_path in specs:
        print(f"[Sealed Eval] Loading {label} from {ckpt_path} ...", flush=True)
        model, tokenizer, eval_args, _ = load_frozen_model(
            ckpt_path, rel2id, args.device, args.bf16
        )
        eval_args.data_dir = args.data_dir
        preds, metrics = score_predictions(
            model, gold_test, aligned_orig_test, tokenizer, rel2id, eval_args
        )
        del model
        metrics.update(
            eval_split="test_sealed",
            checkpoint=str(ckpt_path),
            checkpoint_sha256=file_digest(ckpt_path),
            gold_sha256=digest(gold_test),
            num_predictions=len(preds),
        )
        model_dir = out_root / label / "redocred_test"
        save_json(model_dir / "test_predictions.json", preds)
        save_json(model_dir / "metrics.json", metrics)
        preds_redocred[label] = preds

        re2_model_metrics: dict[str, Any] = {}
        for view_name, (re2_gold, emaps, cov, newly_added, view_sha) in re2_views.items():
            proj_preds = project_predictions_to_re2(preds, emaps, rel2id)
            preds_re2[view_name][label] = proj_preds
            view_scores = official_score(
                proj_preds, re2_gold, train_facts_orig, train_facts_distant
            )
            proj_set = {(p["title"], p["h_idx"], p["t_idx"], p["r"]) for p in proj_preds}
            added_rec = (
                len(proj_set & newly_added) / len(newly_added) if newly_added else None
            )
            view_scores.update(
                view=view_name,
                view_sha256=view_sha,
                newly_added_recall=added_rec,
                newly_added_support=len(newly_added),
                num_projected_predictions=len(proj_preds),
                **cov,
            )
            vdir = out_root / label / "re2docred" / view_name
            save_json(vdir / "projected_predictions.json", proj_preds)
            save_json(vdir / "metrics.json", view_scores)
            re2_model_metrics[view_name] = view_scores

        summary_payload["models"][label] = {
            "checkpoint": str(ckpt_path),
            "redocred_test": metrics,
            "re2docred": re2_model_metrics,
        }
        print(
            f"  -> {label} Re-DocRED Sealed Test: "
            f"F1={100*metrics['f1']:.2f} IgnF1={100*metrics['ign_f1_orig']:.2f} "
            f"P={100*metrics['precision']:.2f} R={100*metrics['recall']:.2f} "
            f"Inter={100*metrics['inter_f1']:.2f} Tail50={100*metrics['long_tail_bottom50_f1']:.2f}",
            flush=True,
        )

    labels = [label for label, _ in specs]
    summary_payload["bootstrap"]["redocred_test"] = compute_bootstrap_matrix(
        labels,
        preds_redocred,
        gold_test,
        primary_label=args.primary_label,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    for view_name, (re2_gold, _, _, _, _) in re2_views.items():
        summary_payload["bootstrap"][view_name] = compute_bootstrap_matrix(
            labels,
            preds_re2[view_name],
            re2_gold,
            primary_label=args.primary_label,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )

    save_json(out_root / "summary.json", summary_payload)

    # Render Markdown summary tables.
    md = [
        "# Final Sealed Test Evaluation Summary",
        "",
        f"Re-DocRED official test (`{len(gold_test)}` docs, SHA-256 `{sealed_meta['sha256'][:12]}...`). "
        f"Paired bootstrap: **{args.n_resamples:,} resamples** (`seed={args.seed}`).",
        "",
        "## Official Re-DocRED Sealed Test",
        "",
        "| Model | F1 | Ign-F1 (orig) | Ign-F1 (dist) | Prec | Rec | Intra-F1 | Inter-F1 | Tail50 | RevRec | RevRec@P80 | Preds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pct = lambda v: f"{100.0 * v:.2f}" if v is not None else "—"
    for label in labels:
        m = summary_payload["models"][label]["redocred_test"]
        md.append(
            f"| {label} | **{pct(m['f1'])}** | {pct(m['ign_f1_orig'])} | {pct(m['ign_f1_distant'])} | "
            f"{pct(m['precision'])} | {pct(m['recall'])} | {pct(m['intra_f1'])} | {pct(m['inter_f1'])} | "
            f"{pct(m['long_tail_bottom50_f1'])} | {pct(m['revised_only_recall'])} | "
            f"{pct(m['revised_only_recall_at_p80'])} | {m['num_predictions']:,} |"
        )
    md.append("")

    if summary_payload["bootstrap"]["redocred_test"]:
        md.extend(
            [
                "### Re-DocRED Sealed Test Paired Bootstrap (10,000 resamples)",
                "",
                "| Comparison | Δ F1 | 95% CI | Verdict |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for row in summary_payload["bootstrap"]["redocred_test"]:
            md.append(
                f"| {row['a']} − {row['b']} | **{100*row['delta_f1']:+.2f}** | "
                f"[{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}] | {row['verdict']} |"
            )
        md.append("")

    for view_name in re2_views:
        cov = summary_payload["re2_views"][view_name]
        md.extend(
            [
                f"## Re²-DocRED Sealed View: `{view_name}`",
                "",
                f"Matched docs: **{cov['matched_docs']}/{cov['re2_total_docs']}** "
                f"({100*cov['doc_coverage']:.1f}%), projected gold triples: "
                f"**{cov['projected_gold_triples']:,}/{cov['re2_total_gold_triples']:,}** "
                f"({100*cov['gold_coverage']:.1f}%), newly added triples: **{cov['newly_added_triples']:,}**.",
                "",
                "| Model | F1 | Ign-F1 (orig) | Prec | Rec | Newly Added Rec | Preds |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label in labels:
            m = summary_payload["models"][label]["re2docred"][view_name]
            md.append(
                f"| {label} | **{pct(m['f1'])}** | {pct(m['ign_f1_orig'])} | "
                f"{pct(m['precision'])} | {pct(m['recall'])} | "
                f"{pct(m['newly_added_recall'])} | {m['num_projected_predictions']:,} |"
            )
        md.append("")
        if summary_payload["bootstrap"].get(view_name):
            md.extend(
                [
                    f"### `{view_name}` Paired Bootstrap",
                    "",
                    "| Comparison | Δ F1 | 95% CI | Verdict |",
                    "| --- | ---: | ---: | --- |",
                ]
            )
            for row in summary_payload["bootstrap"][view_name]:
                md.append(
                    f"| {row['a']} − {row['b']} | **{100*row['delta_f1']:+.2f}** | "
                    f"[{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}] | {row['verdict']} |"
                )
            md.append("")

    report = "\n".join(md).rstrip() + "\n"
    atomic_write(out_root / "summary_tables.md", lambda stream: stream.write(report))
    print(f"[Sealed Eval] Complete. Saved report to {out_root / 'summary_tables.md'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--confirm-frozen-unseal",
        action="store_true",
        default=False,
        help="REQUIRED safety latch: confirm all models/hyperparameters are frozen and authorize unsealing test sets.",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        default=[],
        help="Frozen checkpoints as 'label=/path/to/best.pt' or '/path/to/best.pt'.",
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping model labels to frozen checkpoint paths.",
    )
    parser.add_argument(
        "--primary-label",
        default=None,
        help="Anchor model label for paired bootstrap comparisons (defaults to first checkpoint).",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--re2-dir",
        type=Path,
        default=None,
        help="Optional Re2-DocRED directory (auto-detects data/external/re2_docred or re2docred).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "runs" / "final_sealed_test"
    )
    parser.add_argument("--device", default="cpu", help="Torch device (e.g. 'cuda' or 'cpu').")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # STRICT SAFETY GATE: refuse immediately BEFORE opening any sealed file.
    if not args.confirm_frozen_unseal:
        print(
            "REFUSED: Sealed test evaluation is locked to prevent test leakage.\n"
            "No sealed test files were opened or read.\n"
            "Pass --confirm-frozen-unseal ONLY after all models and hyperparameters are frozen.",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.n_resamples < 1:
        parser.error("--n-resamples must be positive")

    run_sealed_evaluation(args)


if __name__ == "__main__":
    main()
