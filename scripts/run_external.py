#!/usr/bin/env python3
"""Run external benchmark experiments (DWIE, HacRED) without touching sealed test files."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import copy
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Set this before importing torch or initializing CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

EXTERNAL_CORPORA = ("dwie", "hacred")
EXTERNAL_MECHANISMS = ("random", "structured")
EXTERNAL_RHOS = (0.3, 0.5)
EXTERNAL_VARIANTS = (
    "atlop_orig",
    "atlop_oracle",
    "atlop_oracle_atgl",
    "direct_mix",
    "oversample_downweight",
    "finetune",
    "finetune_atgl",
    "soft_atgl_paired",
    "nndr_atgl",
)
TEACHER_VARIANTS = ("finetune", "finetune_atgl")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def default_model_path(corpus):
    if corpus == "hacred":
        local = ROOT / "weights" / "bert-base-chinese"
        return str(local) if local.exists() else "bert-base-chinese"
    if corpus == "dwie":
        local = ROOT / "weights" / "bert-base-cased"
        return str(local) if local.exists() else "bert-base-cased"
    raise ValueError(f"Unsupported corpus: {corpus!r}")


def _load_tokenizer(model_name_or_path):
    from transformers import AutoTokenizer

    local_only = Path(model_name_or_path).exists()
    return AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_only)


def _corpus_dir(args):
    return args.data_root / args.corpus


def _visible_run_dir(args):
    return (
        _corpus_dir(args)
        / "visible"
        / f"{args.mechanism}_rho{args.rho:g}_seed{args.mask_seed}"
    )


def _load_audit_entry(corpus_dir, audit_seed, budget):
    from src import train as experiment

    manifest = experiment.read_json(corpus_dir / "audit_manifests.json")
    seeds = manifest["seeds"]
    seed_key = str(audit_seed)
    if seed_key not in seeds:
        raise ValueError(f"Audit seed {audit_seed} not found in {corpus_dir / 'audit_manifests.json'}")
    for key, entry in seeds[seed_key].items():
        if math.isclose(float(key), budget, rel_tol=0.0, abs_tol=1e-12):
            return entry
    raise ValueError(f"No audit manifest for seed {audit_seed}, budget {budget:g} in {corpus_dir}")


def _load_aligned_train_pairs(args):
    from src import train as experiment

    weak_docs = experiment.read_json(_visible_run_dir(args) / "train_weak.json")
    clean_docs = experiment.read_json(_corpus_dir(args) / "sealed" / "clean_train.json")
    if len(weak_docs) != len(clean_docs):
        raise ValueError("train_weak.json and sealed/clean_train.json document counts differ")
    pairs = []
    for weak, clean in zip(weak_docs, clean_docs):
        if (
            weak["doc_id"] != clean["doc_id"]
            or weak["title"] != clean["title"]
            or weak["fold"] != clean["fold"]
            or weak.get("text_sha256") != clean.get("text_sha256")
        ):
            raise ValueError(f"Weak/clean alignment mismatch at doc_id={weak.get('doc_id')}")
        pairs.append((weak, clean))
    return pairs


def external_training_pool(args, variant):
    """Construct the in-memory paired training pool with strict audit visibility."""
    from src import train as experiment

    pairs = _load_aligned_train_pairs(args)
    if args.val_fold is not None:
        train_pairs = [(w, c) for w, c in pairs if w["fold"] != args.val_fold]
        if not train_pairs:
            raise ValueError(f"Holding out --val-fold {args.val_fold} left an empty training pool")
    else:
        train_pairs = pairs

    pool_ids = {w["doc_id"] for w, _ in train_pairs}
    props = {}
    if variant in experiment.ORACLE_VARIANTS:
        props = {w["doc_id"]: 1.0 for w, _ in train_pairs}
    elif variant != "atlop_orig":
        entry = _load_audit_entry(_corpus_dir(args), args.audit_seed, args.budget)
        all_probs = {
            doc_id: fold["pi_d"]
            for fold in entry["folds"]
            for doc_id in fold["doc_ids"]
        }
        if not all_probs or set(all_probs) != set(entry["doc_ids"]):
            raise ValueError("Audit manifest fold doc_ids do not match entry doc_ids")
        if args.val_fold is not None:
            props = {doc_id: pi for doc_id, pi in all_probs.items() if doc_id in pool_ids}
        else:
            if not set(all_probs) <= pool_ids:
                raise ValueError("Audit selection is not contained in the training pool")
            props = all_probs
        if not props:
            raise ValueError("Audit selection is empty after excluding --val-fold")
        if not all(0 < pi <= 1 for pi in props.values()):
            raise ValueError("Audit inclusion probabilities must be in (0, 1]")

    # Reveal rev_labels ONLY for doc_ids in props; unaudited docs never read clean["labels"].
    visible = []
    for weak, clean in train_pairs:
        doc = {key: value for key, value in weak.items() if key != "rev_labels"}
        if weak["doc_id"] in props:
            doc["rev_labels"] = clean["labels"]
        visible.append(doc)
    return visible, props


def external_validation_data(args):
    """Return (gold_docs, orig_aligned_docs, split_name) using ONLY dev or held-out train fold."""
    from src import train as experiment

    if getattr(args, "defer_eval", False):
        return None, "deferred"

    if args.val_fold is not None:
        pairs = _load_aligned_train_pairs(args)
        val_pairs = [(w, c) for w, c in pairs if w["fold"] == args.val_fold]
        if not val_pairs:
            raise ValueError(f"Validation fold {args.val_fold} contains no documents")
        gold = [dict(c) for _, c in val_pairs]
        aligned = [dict(w) for w, _ in val_pairs]
        return (gold, aligned), f"{args.corpus}_val_fold_{args.val_fold}"

    dev_path = _corpus_dir(args) / "dev.json"
    if dev_path.is_file():
        gold = experiment.read_json(dev_path)
        return (gold, None), f"{args.corpus}_dev"

    raise ValueError(
        f"Corpus {args.corpus!r} has no dev.json; pass --val-fold {{0..4}} for "
        "held-out fold validation or --defer-eval for full 5-fold training."
    )


def visible_relation_freqs(docs):
    """Count relation frequencies strictly from visible orig_labels (zero audit leakage)."""
    counts = Counter()
    for doc in docs:
        for label in doc.get("orig_labels", ()):
            counts[label["r"]] += 1
    return dict(counts)


def external_visible_metadata(args, docs, props, rel2id):
    from src import train as experiment

    return {
        "corpus": args.corpus,
        "mechanism": args.mechanism,
        "rho": args.rho,
        "mask_seed": args.mask_seed,
        "val_fold": args.val_fold,
        "budget": args.budget,
        "audit_seed": args.audit_seed,
        "visible_data_sha256": experiment.digest(docs),
        "pi_audit": {str(k): v for k, v in props.items()},
        "rel2id": rel2id,
    }


def external_imputer_cache_path(args):
    vf = "all" if args.val_fold is None else f"vf{args.val_fold}"
    return (
        args.runs_dir
        / "audit_imputer"
        / args.corpus
        / f"{args.mechanism}_rho{args.rho:g}_m{args.mask_seed}"
        / f"{args.model_tag}_s{args.seed}"
        / f"{vf}_b{args.budget:g}_a{args.audit_seed}"
    )


def score_external_predictions(model, gold, aligned, tokenizer, rel2id, args, *,
                               train_relation_freqs=None, train_facts_orig=()):
    import numpy as np
    from src import train as experiment
    from src.metrics import evaluate_comprehensive

    top_margins = [] if args.variant in experiment.PAIRED_VARIANTS else None
    preds, probs = experiment.predict(
        model, gold, tokenizer, rel2id, args, top_margins=top_margins,
    )
    metrics = evaluate_comprehensive(
        preds,
        gold,
        aligned,
        train_facts_orig or (),
        (),
        probs=probs,
        rel2id=rel2id,
        train_relation_freqs=train_relation_freqs,
    )
    if top_margins:
        quantiles = np.quantile(top_margins, [0.05, 0.25, 0.5, 0.75, 0.95])
        metrics["top_margin_quantiles"] = dict(
            zip(("p05", "p25", "p50", "p75", "p95"), quantiles.tolist())
        )
    return preds, metrics


@contextmanager
def _use_external_scorer(train_relation_freqs, train_facts_orig=()):
    from src import train as experiment

    original = experiment.score_predictions

    def _score(model, gold, aligned, tokenizer, rel2id, args):
        return score_external_predictions(
            model,
            gold,
            aligned,
            tokenizer,
            rel2id,
            args,
            train_relation_freqs=train_relation_freqs,
            train_facts_orig=train_facts_orig,
        )

    experiment.score_predictions = _score
    try:
        yield
    finally:
        experiment.score_predictions = original


def train_external(args):
    from src import train as experiment
    from src.data import load_rel2id

    if args.variant in experiment.FINETUNE_VARIANTS and args.init_checkpoint is None:
        raise ValueError(f"{args.variant} requires --init-checkpoint")
    if args.variant == "atlop_orig" and args.init_checkpoint is not None:
        raise ValueError("atlop_orig starts from the pretrained backbone")
    if args.variant in ({"atlop_orig"} | experiment.ORACLE_VARIANTS):
        args.budget = float(args.variant in experiment.ORACLE_VARIANTS)

    rel2id = load_rel2id(_corpus_dir(args) / "rel2id.json")
    tokenizer = _load_tokenizer(args.model_name_or_path)
    docs, props = external_training_pool(args, args.variant)
    validation, split_name = external_validation_data(args)
    args.dev_track = split_name

    imputer_dir = None
    if args.variant in experiment.IMPUTED:
        imputer_dir = args.imputer_dir or external_imputer_cache_path(args)
        metadata = experiment.read_json(imputer_dir / "manifest.json")
        expected = external_visible_metadata(args, docs, props, rel2id)
        if not all(metadata.get(key) == value for key, value in expected.items()):
            raise ValueError("Imputer cache does not match the visible training data and audit")

    rel_freqs = visible_relation_freqs(docs)
    with _use_external_scorer(rel_freqs):
        experiment.fit_model(
            args,
            docs,
            props,
            tokenizer,
            rel2id,
            output_dir=args.output_dir,
            imputer_dir=imputer_dir,
            validation=validation,
        )


def train_external_audit_teachers(args):
    """Fit outer-fold audit teachers on the visible training pool and cache OOF m_d."""
    import torch
    from src import train as experiment
    from src.data import load_rel2id

    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be finite and > 0")

    docs, props = external_training_pool(args, "finetune")
    original = experiment.original_pool(docs)
    folds = sorted({doc["fold"] for doc in original})
    if len(folds) < 2:
        raise ValueError(f"Need at least two nonempty outer folds, got {folds}")

    rel2id = load_rel2id(_corpus_dir(args) / "rel2id.json")
    pool_hash = experiment.digest(original)
    initialization = experiment.load_original_checkpoint(
        args.init_checkpoint, pool_hash, rel2id, require_no_revisions=True,
    )
    tokenizer = _load_tokenizer(args.model_name_or_path)
    cache = args.output_dir or external_imputer_cache_path(args)
    settings = {
        key: getattr(args, key)
        for key in (
            "seed", "model_name_or_path", "max_seq_length", "epochs", "max_updates",
            "grad_accum", "encoder_lr", "head_lr", "weight_decay", "warmup_ratio",
            "grad_clip", "device", "bf16", "grad_checkpointing", "temperature",
            "teacher_variant", "atgl_alpha",
        )
    }
    settings.update(
        original_pool_sha256=pool_hash,
        init_checkpoint_sha256=initialization[1],
        rel2id=rel2id,
        folds=folds,
    )

    teacher_args = copy(args)
    teacher_args.variant = args.teacher_variant
    teacher_args.save_update = None
    teacher_args.select_last = False
    teacher_args.dev_track = "deferred"

    audited = [doc for doc in docs if doc["doc_id"] in props]
    completion = cache / "manifest.json"
    completion.unlink(missing_ok=True)
    fold_rates = {}
    for fold in folds:
        # Only source-fold audited records carry revisions; target fold uses orig_labels only.
        target = [doc for doc in original if doc["fold"] == fold]
        source = [doc for doc in audited if doc["fold"] != fold]
        if not source:
            raise ValueError(f"No source audits for outer fold {fold}")
        source_props = {doc["doc_id"]: props[doc["doc_id"]] for doc in source}
        fold_dir = cache / "folds" / f"fold_{fold}"
        marker = fold_dir / "cache_manifest.json"
        provenance = {
            "settings": settings,
            "fold": fold,
            "source_data_sha256": experiment.digest(source),
            "source_pi_audit": {str(key): value for key, value in source_props.items()},
        }
        if (
            marker.is_file()
            and (fold_dir / "best.pt").is_file()
            and all((cache / "docs" / f"{doc['doc_id']}.npz").is_file() for doc in target)
        ):
            cached = experiment.read_json(marker)
            if cached["provenance"] == provenance:
                fold_rates[str(fold)] = cached["b_del"]
                continue
        marker.unlink(missing_ok=True)

        deleted_s1 = total_s1 = 0
        for sample in experiment.dataset(source, tokenizer, rel2id, args, "paired"):
            observed = sample["orig_labels"][:, 1:].bool()
            revised = sample["rev_labels"][:, 1:].bool()
            total_s1 += int(observed.sum())
            deleted_s1 += int((observed & ~revised).sum())
        b_del = (deleted_s1 + 0.5) / (total_s1 + 1.0)

        teacher_args.output_dir = fold_dir
        model = experiment.fit_model(
            teacher_args,
            source,
            source_props,
            tokenizer,
            rel2id,
            output_dir=fold_dir,
            initialization=initialization,
        )
        model.eval()
        target_data = experiment.dataset(target, tokenizer, rel2id, args, "orig")
        with torch.inference_mode():
            for index, doc in enumerate(target):
                batch = experiment.microbatch(target_data, index)
                logits = experiment.forward(model, batch, args, bf16=False)["logits"].float()
                margin = logits[:, 1:] - logits[:, :1]
                m_d = (margin / args.temperature).sigmoid().cpu()
                m_d.masked_fill_(batch["orig_labels"][0][:, 1:].bool(), 1.0 - b_del)
                experiment.save_npz(cache / "docs" / f"{doc['doc_id']}.npz", m_d=m_d.numpy())
        del model
        fold_rates[str(fold)] = b_del
        experiment.save_json(marker, {"provenance": provenance, "b_del": b_del})

    del initialization
    diagnostics = experiment.audit_teacher_diagnostics(
        cache, experiment.dataset(audited, tokenizer, rel2id, args, "paired"),
    )
    experiment.save_json(cache / "diagnostics.json", {**diagnostics, "b_del_by_fold": fold_rates})
    experiment.save_json(
        completion,
        {
            **external_visible_metadata(args, docs, props, rel2id),
            "method": "audit_finetuned_teachers",
            "settings": settings,
        },
    )
    print(cache)


def eval_external_dev(args):
    """Score a frozen checkpoint on hacred/dev.json or a held-out training fold (never sealed test)."""
    import torch
    from src import train as experiment
    from src.data import load_rel2id

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    rel2id = load_rel2id(_corpus_dir(args) / "rel2id.json")
    if config["rel2id"] != rel2id:
        raise ValueError("Checkpoint uses a different relation ID mapping")
    for key in ("model_name_or_path", "max_seq_length", "variant", "max_pred_per_pair"):
        setattr(args, key, config[key])
    args.grad_checkpointing = False
    args.defer_eval = False

    validation, split_name = external_validation_data(args)
    gold, aligned = validation
    train_docs, _ = external_training_pool(args, "atlop_orig")
    rel_freqs = visible_relation_freqs(train_docs)

    tokenizer = _load_tokenizer(args.model_name_or_path)
    model = experiment.new_model(args, rel2id)
    model.load_state_dict(checkpoint["model"])
    del checkpoint

    preds, metrics = score_external_predictions(
        model,
        gold,
        aligned,
        tokenizer,
        rel2id,
        args,
        train_relation_freqs=rel_freqs,
    )
    metrics.update(
        eval_split=split_name,
        checkpoint_sha256=experiment.file_digest(args.checkpoint),
        gold_sha256=experiment.digest(gold),
    )
    output_dir = args.output_dir or args.checkpoint.parent / split_name
    experiment.save_json(output_dir / "dev_predictions.json", preds)
    experiment.save_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def build_parser():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    common_data = argparse.ArgumentParser(add_help=False)
    common_data.add_argument("--corpus", choices=EXTERNAL_CORPORA, required=True)
    common_data.add_argument("--mechanism", choices=EXTERNAL_MECHANISMS, default="structured")
    common_data.add_argument("--rho", type=float, choices=EXTERNAL_RHOS, default=0.5)
    common_data.add_argument("--mask-seed", type=int, default=1337)
    common_data.add_argument("--audit-seed", type=int, default=1337)
    common_data.add_argument("--budget", type=float, default=0.10)
    common_data.add_argument("--val-fold", type=int, choices=range(5), default=None,
                             help="optional held-out fold for validation (e.g. 0 for DWIE)")
    common_data.add_argument("--data-root", type=Path,
                             default=ROOT / "data" / "processed" / "external")
    common_data.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "external")
    common_data.add_argument("--seed", type=int, default=1337)
    common_data.add_argument("--model-tag", default=None)

    compute = argparse.ArgumentParser(add_help=False)
    compute.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    optimizer = argparse.ArgumentParser(add_help=False, parents=[common_data, compute])
    optimizer.add_argument("--model-name-or-path", "--model", default=None)
    optimizer.add_argument("--max-seq-length", type=positive_int, default=1024)
    optimizer.add_argument("--epochs", type=positive_int, default=10)
    optimizer.add_argument("--max-updates", type=positive_int,
                           help="override the epoch schedule")
    optimizer.add_argument("--grad-accum", type=positive_int, default=8)
    optimizer.add_argument("--encoder-lr", type=float,
                           help="auto by backbone unless overridden")
    optimizer.add_argument("--head-lr", type=float, default=1e-4)
    optimizer.add_argument("--weight-decay", type=float, default=0.01)
    optimizer.add_argument("--warmup-ratio", type=float, default=0.06)
    optimizer.add_argument("--grad-clip", type=float, default=1.0)
    optimizer.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    optimizer.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction,
                           default=True)

    teachers = commands.add_parser(
        "train-audit-teachers",
        parents=[optimizer],
        help="fine-tune outer-fold audit teachers and cache held-out probabilities",
    )
    teachers.add_argument("--init-checkpoint", type=Path, required=True)
    teachers.add_argument("--temperature", type=float, default=1.0)
    teachers.add_argument("--teacher-variant", choices=TEACHER_VARIANTS, default="finetune")
    teachers.add_argument("--atgl-alpha", type=float, default=16.5)
    teachers.add_argument("--output-dir", type=Path)
    teachers.set_defaults(handler=train_external_audit_teachers)

    train_cmd = commands.add_parser(
        "train",
        parents=[optimizer],
        help="train one external benchmark variant",
    )
    train_cmd.add_argument("--output-dir", type=Path, required=True)
    train_cmd.add_argument("--variant", choices=EXTERNAL_VARIANTS, required=True)
    train_cmd.add_argument("--init-checkpoint", type=Path)
    train_cmd.add_argument("--imputer-dir", type=Path)
    train_cmd.add_argument("--save-update", type=positive_int,
                           help="save warm_start.pt at this update")
    train_cmd.add_argument("--audit-oversample", type=float, default=4)
    train_cmd.add_argument("--neg-weight", type=float, default=0.5)
    train_cmd.add_argument("--margin-core", type=float, default=6.0)
    train_cmd.add_argument("--margin-tail", type=float, default=2.0)
    train_cmd.add_argument("--bounded-margin", action=argparse.BooleanOptionalAction, default=True)
    train_cmd.add_argument("--lambda-g", type=float, default=0.25)
    train_cmd.add_argument("--ctrl-beta", type=float, default=0.05)
    train_cmd.add_argument("--atgl-alpha", type=float, default=16.5)
    train_cmd.add_argument("--max-pred-per-pair", type=positive_int, default=4)
    train_cmd.add_argument("--select-last", action="store_true",
                           help="score only the final checkpoint")
    train_cmd.add_argument("--defer-eval", action="store_true",
                           help="skip validation scoring during training")
    train_cmd.set_defaults(handler=train_external)

    eval_cmd = commands.add_parser(
        "eval-dev",
        parents=[common_data, compute],
        help="score a frozen checkpoint on hacred/dev.json or a held-out training fold",
    )
    eval_cmd.add_argument("--checkpoint", type=Path, required=True)
    eval_cmd.add_argument("--output-dir", type=Path)
    eval_cmd.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    eval_cmd.set_defaults(handler=eval_external_dev)

    return parser


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow omitting the "train" subcommand when passing flags directly (e.g., --corpus dwie ...).
    if raw_argv and raw_argv[0] not in {"train", "train-audit-teachers", "eval-dev", "-h", "--help"}:
        if raw_argv[0].startswith("-"):
            raw_argv = ["train", *raw_argv]

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if getattr(args, "model_name_or_path", None) is None and args.command != "eval-dev":
        args.model_name_or_path = default_model_path(args.corpus)
    if args.model_tag is None and getattr(args, "model_name_or_path", None):
        args.model_tag = Path(args.model_name_or_path).name

    if hasattr(args, "budget") and not 0 <= args.budget <= 1:
        parser.error("--budget must be between 0 and 1")
    if hasattr(args, "warmup_ratio") and not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.command == "train":
        if not (
            args.audit_oversample >= 1
            and 0 <= args.neg_weight <= 1
            and args.margin_core >= 0
            and args.margin_tail > 0
        ):
            parser.error("invalid audit oversampling, negative weight, or margin bounds")
        if not math.isfinite(args.lambda_g) or args.lambda_g < 0:
            parser.error("--lambda-g must be finite and >= 0")
        if not math.isfinite(args.ctrl_beta) or args.ctrl_beta < 0:
            parser.error("--ctrl-beta must be finite and >= 0")
        if not math.isfinite(args.atgl_alpha) or args.atgl_alpha <= 0:
            parser.error("--atgl-alpha must be finite and > 0")
    if args.command == "train-audit-teachers":
        if not math.isfinite(args.atgl_alpha) or args.atgl_alpha <= 0:
            parser.error("--atgl-alpha must be finite and > 0")

    args.handler(args)


if __name__ == "__main__":
    main()
