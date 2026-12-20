"""Leak-free baseline runners (P³M, CAST, LogicST) and active-audit manifest builder."""

from collections import Counter, defaultdict
from copy import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup

from src.active_audit import (
    DEFAULT_SEEDS,
    build_active_audit_manifests,
    score_document,
)
from src.baselines.p3m import P3MModel, estimate_paired_priors
from src.baselines.self_training import (
    cast_precision_recall,
    cast_pseudo_labels,
    cast_sampling_rates,
    logicst_diagnose,
    mine_logic_rules,
    update_margin_bank,
)
from src.data import DocREDataset, load_rel2id
from src.losses import at_loss, decode_atlop
from src.model import ATLOPModel
from src import train as experiment


BASELINE_VARIANTS = ("p3m", "cast", "logicst")
DEV_TRACKS = experiment.DEV_TRACKS
EVAL_SPLITS = ("audit_split_dev", "dev_clean_499", "public_dev", "test_sealed")


def _track_name(dev_track):
    return "audit_split_dev" if dev_track == "audit_split_dev" else "zero_extra_dev"


def _manifest_path(args):
    override = getattr(args, "manifest_path", None)
    return Path(override) if override is not None else args.data_dir / "audit_manifests.json"


def load_manifest_track(args):
    """Load the active track from audit_manifests.json or a custom manifest path."""
    path = _manifest_path(args)
    raw = experiment.read_json(path)
    track = _track_name(args.dev_track)
    if track in raw:
        return raw[track], path
    if "seeds" in raw and "paid_dev_ids" in raw:
        return raw, path
    raise ValueError(f"Manifest at {path} does not contain track {track!r}")


def _extract_entry_probs(entry):
    """Read per-document inclusion probabilities from flat or stratified fold layouts."""
    probs = {}
    for fold in entry["folds"]:
        if "strata" in fold:
            for cell in fold["strata"]:
                pi = float(cell["pi_d"])
                for doc_id in cell["doc_ids"]:
                    probs[int(doc_id)] = pi
        else:
            pi = float(fold["pi_d"])
            for doc_id in fold["doc_ids"]:
                probs[int(doc_id)] = pi
    return probs


def load_manifest_entry(args, budget):
    """Return the seed/budget entry from the selected manifest."""
    manifest, path = load_manifest_track(args)
    seed_key = str(args.audit_seed)
    if seed_key not in manifest["seeds"]:
        raise ValueError(f"Audit seed {seed_key} not found in {path}")
    for key, entry in manifest["seeds"][seed_key].items():
        if float(key) == float(budget):
            if not entry["available"]:
                raise ValueError(
                    f"Budget {budget:g} is unavailable under {_track_name(args.dev_track)}"
                )
            return entry, manifest, path
    raise ValueError(
        f"No audit manifest for {_track_name(args.dev_track)}, "
        f"seed {args.audit_seed}, budget {budget:g} in {path}"
    )


def load_training_pool(args):
    """Load visible training documents and audit propensities with strict budget isolation.

    Under --dev-track audit_split_dev, paid dev documents are removed before any
    downstream processing. When budget == 0, rev_labels are stripped from every
    document. When budget > 0, rev_labels are stripped from every unaudited doc.
    """
    docs = experiment.read_json(args.data_dir / "paired_train.json")
    manifest, manifest_path = load_manifest_track(args)
    held_out = (
        set(map(int, manifest["paid_dev_ids"]))
        if args.dev_track == "audit_split_dev"
        else set()
    )
    docs = [doc for doc in docs if int(doc["doc_id"]) not in held_out]
    probs = {}
    if args.budget > 0:
        entry, _, _ = load_manifest_entry(args, args.budget)
        probs = _extract_entry_probs(entry)
        pool = {int(doc["doc_id"]) for doc in docs}
        expected_ids = set(map(int, entry["doc_ids"]))
        if not probs or set(probs) != expected_ids or not set(probs) <= pool:
            raise ValueError("Audit selection must be nonempty and contained in the training pool")
        if not all(0 < pi <= 1 for pi in probs.values()):
            raise ValueError("Audit inclusion probabilities must be in (0, 1]")
    visible = [
        {
            key: value
            for key, value in doc.items()
            if key != "rev_labels" or int(doc["doc_id"]) in probs
        }
        for doc in docs
    ]
    return visible, probs, manifest_path


def evaluation_split_data(args, split):
    """Load (gold, aligned) for audit_split_dev, dev_clean_499/public_dev, or test_sealed."""
    if split == "audit_split_dev":
        manifest, _ = load_manifest_track(args)
        ids = set(map(int, manifest["paid_dev_ids"]))
        if not ids:
            raise ValueError("audit_split_dev requested but paid_dev_ids is empty")
        paired = [
            doc
            for doc in experiment.read_json(args.data_dir / "paired_train.json")
            if int(doc["doc_id"]) in ids
        ]
        return [dict(doc, labels=doc["rev_labels"]) for doc in paired], paired
    if split in {"dev_clean_499", "public_dev"}:
        return (
            experiment.read_json(args.data_dir / "dev_clean.json"),
            experiment.read_json(args.data_dir / "dev_orig_aligned.json"),
        )
    if split == "test_sealed":
        eval_args = copy(args)
        eval_args.eval_split = "test_sealed"
        return experiment.evaluation_data(eval_args, "test_sealed")
    raise ValueError(f"Unsupported evaluation split: {split!r}")


def new_atlop_model(args, rel2id):
    return ATLOPModel(
        args.model_name_or_path,
        num_labels=len(rel2id),
        emb_size=getattr(args, "emb_size", 768),
        block_size=getattr(args, "block_size", 64),
        grad_checkpointing=args.grad_checkpointing,
    ).to(torch.device(args.device))


def new_p3m_model(args, rel2id):
    return P3MModel(
        args.model_name_or_path,
        num_labels=len(rel2id),
        emb_size=getattr(args, "emb_size", 768),
        block_size=getattr(args, "block_size", 64),
        dropout_rate=getattr(args, "dropout_rate", 0.2),
        grad_checkpointing=args.grad_checkpointing,
    ).to(torch.device(args.device))


def load_warm_start(model, path, pool_hash, rel2id, *, allow_head_mismatch=False):
    """Load a verified atlop_orig warm-start checkpoint without label leakage."""
    state, file_hash = experiment.load_original_checkpoint(
        path, pool_hash, rel2id, require_no_revisions=True,
    )
    if not allow_head_mismatch:
        model.load_state_dict(state, strict=True)
        return file_hash
    filtered = {k: v for k, v in state.items() if not k.startswith("bilinear.")}
    incompatible = model.load_state_dict(filtered, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected warm-start keys: {incompatible.unexpected_keys}")
    non_head_missing = [k for k in incompatible.missing_keys if not k.startswith("bilinear.")]
    if non_head_missing:
        raise ValueError(f"Missing non-head warm-start keys: {non_head_missing}")
    return file_hash


def build_optimizer(model, args, total_updates):
    encoder_lr = args.encoder_lr
    if encoder_lr is None:
        arch = AutoConfig.from_pretrained(args.model_name_or_path).model_type
        encoder_lr = 3e-5 if arch == "roberta" else 5e-5
    encoder_ids = {id(param) for param in model.encoder.parameters()}
    optim_groups = []
    for is_encoder, lr in ((True, encoder_lr), (False, args.head_lr)):
        for decay in (False, True):
            params_group = [
                p
                for p in model.parameters()
                if p.requires_grad
                and (id(p) in encoder_ids) == is_encoder
                and (p.ndim > 1) == decay
            ]
            if params_group:
                optim_groups.append(
                    {
                        "params": params_group,
                        "lr": lr,
                        "weight_decay": args.weight_decay if decay else 0.0,
                    }
                )
    optimizer = torch.optim.AdamW(optim_groups)
    warmup = math.floor(args.warmup_ratio * total_updates)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    return optimizer, scheduler, encoder_lr, warmup


def _save_checkpoint(output_dir, filename, model, config, update):
    experiment.atomic_write(
        output_dir / filename,
        lambda stream: torch.save(
            {"model": model.state_dict(), "config": config, "update": update}, stream,
        ),
        binary=True,
    )


def _base_config(args, docs, audit, props, rel2id, *, pool_hash, init_hash,
                 manifest_path, total_updates, encoder_lr, warmup, extra=None):
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "handler"
    }
    config.update(
        train_docs=len(docs),
        revised_train_docs=len(audit),
        audited_train_docs=len(audit),
        audited_ids=[docs[i]["doc_id"] for i in audit],
        pi_audit=props,
        rel2id=rel2id,
        max_updates=total_updates,
        encoder_lr=encoder_lr,
        warmup_updates=warmup,
        audit_rate=len(audit) / len(docs),
        residual_weight_ess=(
            sum(1 / pi for pi in props.values()) ** 2
            / sum(1 / pi**2 for pi in props.values())
        ) if props else None,
        init_checkpoint_sha256=init_hash,
        original_pool_sha256=pool_hash,
        manifest_path=str(manifest_path),
        manifest_sha256=experiment.file_digest(manifest_path),
    )
    if extra:
        config.update(extra)
    return config


def _primary_validation(args):
    if args.dev_track == "zero_extra_dev" or getattr(args, "defer_eval", False):
        return None
    return evaluation_split_data(args, args.dev_track)


def _finalize_metrics(model, output_dir, config, tokenizer, rel2id, args, *,
                      best_epoch, update, t_start, evaluation, validation):
    device = torch.device(args.device)
    metrics = {
        "best_epoch": best_epoch,
        "updates": update,
        "eval_split": None,
        "elapsed_seconds": time.monotonic() - t_start,
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }
    preds = []
    if evaluation is not None:
        preds, scores = evaluation
        metrics.update(
            scores,
            eval_split=args.dev_track,
            gold_sha256=experiment.digest(validation[0]),
        )
    experiment.save_json(output_dir / "dev_predictions.json", preds)

    if getattr(args, "eval_dev_clean", False):
        best_ckpt = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["model"])
        gold_clean, aligned_clean = evaluation_split_data(args, "dev_clean_499")
        clean_preds, clean_metrics = experiment.score_predictions(
            model, gold_clean, aligned_clean, tokenizer, rel2id, args,
        )
        clean_metrics.update(
            eval_split="dev_clean_499",
            checkpoint_sha256=experiment.file_digest(output_dir / "best.pt"),
            gold_sha256=experiment.digest(gold_clean),
        )
        experiment.save_json(output_dir / "dev_clean_499_predictions.json", clean_preds)
        experiment.save_json(output_dir / "dev_clean_499" / "metrics.json", clean_metrics)
        metrics["dev_clean_499"] = clean_metrics

    experiment.save_json(output_dir / "metrics.json", metrics)
    return metrics


def _sample_doc_index(rng, indices, audit_set, oversample_weight):
    if oversample_weight <= 1.0 or not audit_set:
        return rng.choice(indices)
    weights = [oversample_weight if idx in audit_set else 1.0 for idx in indices]
    return rng.choices(indices, weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# 1. P³M Runner (Wang et al., AAAI 2024)
# ---------------------------------------------------------------------------

def run_p3m(args):
    """Train P³M on 0% original labels or a matched paired-audit budget."""
    args.variant = "p3m"
    experiment.seed_everything(args.seed)
    device = torch.device(args.device)
    t_start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    docs, props, manifest_path = load_training_pool(args)
    pool_hash = experiment.digest(experiment.original_pool(docs))
    validation = _primary_validation(args)

    mode = "orig" if not props else "paired"
    data = experiment.dataset(docs, tokenizer, rel2id, args, mode)
    audit = [i for i, doc in enumerate(docs) if int(doc["doc_id"]) in props]
    audit_set = set(audit)

    # Estimate priors strictly from visible labels (zero leakage).
    orig_by_doc = {}
    revised_by_doc = {}
    for index, doc in enumerate(docs):
        sample = data[index]
        doc_id = int(doc["doc_id"])
        orig_by_doc[doc_id] = sample["orig_labels"]
        if index in audit_set:
            revised_by_doc[doc_id] = sample["rev_labels"]
    observed_prior, clean_prior = estimate_paired_priors(
        orig_by_doc,
        revised_by_doc,
        props,
        prior_multiple=args.prior_multiple,
    )
    observed_prior_dev = observed_prior.to(device)
    clean_prior_dev = clean_prior.to(device)

    model = new_p3m_model(args, rel2id)
    init_hash = None
    if args.init_checkpoint is not None:
        init_hash = load_warm_start(
            model, args.init_checkpoint, pool_hash, rel2id, allow_head_mismatch=True,
        )

    updates_per_epoch = math.ceil(len(docs) / args.grad_accum)
    total_updates = args.max_updates or args.epochs * updates_per_epoch
    optimizer, scheduler, encoder_lr, warmup = build_optimizer(model, args, total_updates)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _base_config(
        args, docs, audit, props, rel2id,
        pool_hash=pool_hash,
        init_hash=init_hash,
        manifest_path=manifest_path,
        total_updates=total_updates,
        encoder_lr=encoder_lr,
        warmup=warmup,
        extra={
            "observed_prior": observed_prior.tolist(),
            "clean_prior": clean_prior.tolist(),
            "emb_size": model.emb_size,
            "block_size": model.block_size,
        },
    )
    (output_dir / "metrics.json").unlink(missing_ok=True)
    experiment.save_json(output_dir / "config.json", config)

    amp = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    indices = list(range(len(docs)))
    rng = random.Random(args.seed)
    history = []
    best_score = -math.inf
    best_epoch = None
    evaluation = None
    update = 0

    while update < total_updates:
        model.train()
        epoch_start = update
        batch_losses, grad_norms = [], []
        while update < min(epoch_start + updates_per_epoch, total_updates):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                idx = _sample_doc_index(rng, indices, audit_set, args.audit_oversample)
                batch = experiment.microbatch(data, idx)
                n_pairs = batch["num_pairs"][0]
                if not n_pairs:
                    continue
                is_audited = idx in audit_set
                labels = batch["rev_labels" if is_audited else "orig_labels"][0].to(device)
                trusted = torch.full((n_pairs,), is_audited, dtype=torch.bool, device=device)
                model_inputs = {
                    "input_ids": batch["input_ids"].to(device),
                    "attention_mask": batch["attention_mask"].to(device),
                    "entity_pos": batch["entity_pos"],
                    "hts": batch["hts"],
                }
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    result = model.training_loss(
                        model_inputs,
                        labels,
                        observed_prior_dev,
                        clean_prior_dev,
                        trusted=trusted,
                        positive_dropout=args.positive_dropout,
                        mixup_rate=args.mixup_rate,
                        mixup_alpha=args.mixup_alpha,
                        scale=args.p3m_scale,
                        beta=args.p3m_beta,
                        gamma=args.p3m_gamma,
                    )
                loss = result["loss"]
                (loss / args.grad_accum).backward()
                batch_losses.append(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True,
            )
            grad_norms.append(norm.detach())
            optimizer.step()
            scheduler.step()
            update += 1

        record = {
            "epoch": len(history) + 1,
            "updates": update,
            "train_loss": torch.stack(batch_losses).mean().item() if batch_losses else 0.0,
            "mean_grad_norm": torch.stack(grad_norms).mean().item(),
            "max_grad_norm": torch.stack(grad_norms).max().item(),
        }
        if validation is not None and (not args.select_last or update == total_updates):
            preds, dev_metrics = experiment.score_predictions(
                model, *validation, tokenizer, rel2id, args,
            )
            record["dev"] = dev_metrics
            if args.select_last or dev_metrics["f1"] > best_score:
                best_score = dev_metrics["f1"]
                best_epoch = record["epoch"]
                evaluation = (preds, dev_metrics)
                _save_checkpoint(output_dir, "best.pt", model, config, update)
        history.append(record)
        experiment.save_json(output_dir / "history.json", history)

    if evaluation is None:
        best_epoch = len(history)
        _save_checkpoint(output_dir, "best.pt", model, config, update)
    _finalize_metrics(
        model, output_dir, config, tokenizer, rel2id, args,
        best_epoch=best_epoch, update=update, t_start=t_start,
        evaluation=evaluation, validation=validation,
    )
    return model


# ---------------------------------------------------------------------------
# 2. CAST Runner (ACL 2023 — Dual-Student Iterative Self-Training)
# ---------------------------------------------------------------------------

def _split_dual_halves(docs, audit_set):
    """Deterministically partition the pool into two balanced halves stratified by (fold, audited)."""
    groups = defaultdict(list)
    for idx, doc in enumerate(docs):
        groups[(int(doc["fold"]), idx in audit_set)].append(idx)
    half_a, half_b = [], []
    toggle = 0
    for key in sorted(groups):
        for idx in sorted(groups[key], key=lambda i: int(docs[i]["doc_id"])):
            if toggle % 2 == 0:
                half_a.append(idx)
            else:
                half_b.append(idx)
            toggle += 1
    if not half_a or not half_b:
        raise ValueError("CAST dual-student training requires at least two training documents")
    return sorted(half_a), sorted(half_b)


def _train_atlop_student(
    args, docs, data, indices, label_tensors, audit_set, rel2id, tokenizer, *,
    seed, total_updates, updates_per_epoch, pool_hash, init_checkpoint,
    validation=None, output_dir=None, config=None,
):
    """Train one ATLOP student on `indices` using `label_tensors[index]`."""
    experiment.seed_everything(seed)
    device = torch.device(args.device)
    model = new_atlop_model(args, rel2id)
    init_hash = None
    if init_checkpoint is not None:
        init_hash = load_warm_start(
            model, init_checkpoint, pool_hash, rel2id, allow_head_mismatch=False,
        )
    optimizer, scheduler, encoder_lr, warmup = build_optimizer(model, args, total_updates)
    rng = random.Random(seed)
    history = []
    best_score = -math.inf
    best_epoch = None
    evaluation = None
    update = 0

    while update < total_updates:
        model.train()
        epoch_start = update
        batch_losses, grad_norms = [], []
        while update < min(epoch_start + updates_per_epoch, total_updates):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                idx = _sample_doc_index(rng, indices, audit_set, args.audit_oversample)
                batch = experiment.microbatch(data, idx)
                if not batch["num_pairs"][0]:
                    continue
                logits = experiment.forward(model, batch, args, bf16=True)["logits"].float()
                target = label_tensors[idx].to(device)
                loss = at_loss(logits, target)
                (loss / args.grad_accum).backward()
                batch_losses.append(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True,
            )
            grad_norms.append(norm.detach())
            optimizer.step()
            scheduler.step()
            update += 1

        record = {
            "epoch": len(history) + 1,
            "updates": update,
            "train_loss": torch.stack(batch_losses).mean().item() if batch_losses else 0.0,
            "mean_grad_norm": torch.stack(grad_norms).mean().item(),
            "max_grad_norm": torch.stack(grad_norms).max().item(),
        }
        if validation is not None and output_dir is not None and (
            not args.select_last or update == total_updates
        ):
            preds, dev_metrics = experiment.score_predictions(
                model, *validation, tokenizer, rel2id, args,
            )
            record["dev"] = dev_metrics
            if args.select_last or dev_metrics["f1"] > best_score:
                best_score = dev_metrics["f1"]
                best_epoch = record["epoch"]
                evaluation = (preds, dev_metrics)
                _save_checkpoint(output_dir, "best.pt", model, config, update)
        history.append(record)
        if output_dir is not None:
            experiment.save_json(output_dir / "history.json", history)

    if output_dir is not None and evaluation is None:
        best_epoch = len(history)
        _save_checkpoint(output_dir, "best.pt", model, config, update)
    return model, history, best_epoch, evaluation, update, init_hash, encoder_lr, warmup


@torch.no_grad()
def _predict_logits_for_indices(model, data, indices, args):
    model.eval()
    logits_by_index = {}
    with torch.inference_mode():
        for idx in indices:
            batch = experiment.microbatch(data, idx)
            logits_by_index[idx] = experiment.forward(
                model, batch, args, bf16=False,
            )["logits"].float().cpu()
    return logits_by_index


def _estimate_cast_rates(
    oof_logits, data, docs, audit, props, rel2id, *,
    model_a, model_b, tokenizer, args, validation,
):
    """Estimate per-relation precision and recall strictly from permitted labels.

    - Matched paired budget (audit nonempty): HT-weighted OOF audited predictions.
    - 0% budget with permitted dev split: average dual-student predictions on dev.
    - 0% budget under zero_extra_dev: OOF predictions against visible orig_labels.
    """
    num_labels = len(rel2id)
    preds_list, gold_list, weight_list = [], [], []
    if audit:
        source = "oof_audited_ht"
        for idx in audit:
            logits = oof_logits[idx]
            if not len(logits):
                continue
            preds_list.append(decode_atlop(logits, num_labels, args.max_pred_per_pair))
            gold_list.append(data[idx]["rev_labels"])
            inv_pi = 1.0 / props[int(docs[idx]["doc_id"])]
            weight_list.append(torch.full((len(logits),), inv_pi, dtype=torch.float64))
    elif validation is not None:
        source = f"permitted_dev:{args.dev_track}"
        dev_data = experiment.dataset(validation[0], tokenizer, rel2id, args, "rev")
        model_a.eval()
        model_b.eval()
        with torch.inference_mode():
            for idx in range(len(dev_data)):
                batch = experiment.microbatch(dev_data, idx)
                if not batch["num_pairs"][0]:
                    continue
                la = experiment.forward(model_a, batch, args, bf16=False)["logits"].float().cpu()
                lb = experiment.forward(model_b, batch, args, bf16=False)["logits"].float().cpu()
                logits = 0.5 * (la + lb)
                preds_list.append(decode_atlop(logits, num_labels, args.max_pred_per_pair))
                gold_list.append(batch["rev_labels"][0])
    else:
        source = "oof_orig_only"
        for idx in range(len(docs)):
            logits = oof_logits[idx]
            if not len(logits):
                continue
            preds_list.append(decode_atlop(logits, num_labels, args.max_pred_per_pair))
            gold_list.append(data[idx]["orig_labels"])

    if not preds_list:
        zeros = torch.zeros(num_labels - 1, dtype=torch.float64)
        return zeros, zeros, source
    predictions = torch.cat(preds_list, dim=0)
    gold = torch.cat(gold_list, dim=0)
    pair_weights = torch.cat(weight_list, dim=0) if weight_list else None
    precision, recall = cast_precision_recall(predictions, gold, pair_weights=pair_weights)
    return precision, recall, source


def run_cast(args):
    """Train CAST dual-student iterative self-training on 0% or matched paired budget."""
    args.variant = "cast"
    experiment.seed_everything(args.seed)
    device = torch.device(args.device)
    t_start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    docs, props, manifest_path = load_training_pool(args)
    pool_hash = experiment.digest(experiment.original_pool(docs))
    validation = _primary_validation(args)

    mode = "orig" if not props else "paired"
    data = experiment.dataset(docs, tokenizer, rel2id, args, mode)
    audit = [i for i, doc in enumerate(docs) if int(doc["doc_id"]) in props]
    audit_set = set(audit)
    half_a, half_b = _split_dual_halves(docs, audit_set)

    visible_labels = [
        data[i]["rev_labels"].clone() if i in audit_set else data[i]["orig_labels"].clone()
        for i in range(len(docs))
    ]
    current_labels = [tensor.clone() for tensor in visible_labels]

    full_updates_per_epoch = math.ceil(len(docs) / args.grad_accum)
    final_total_updates = args.max_updates or args.epochs * full_updates_per_epoch
    student_updates_per_epoch = max(1, math.ceil(max(len(half_a), len(half_b)) / args.grad_accum))
    student_total_updates = (
        args.cast_student_updates
        or args.max_updates
        or max(1, args.epochs // max(1, args.cast_rounds)) * student_updates_per_epoch
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").unlink(missing_ok=True)

    round_summaries = []
    init_hash = None
    for round_idx in range(args.cast_rounds):
        seed_a = args.seed + 1000 * (round_idx + 1) + 1
        seed_b = args.seed + 1000 * (round_idx + 1) + 2
        student_a, hist_a, _, _, _, init_hash, _, _ = _train_atlop_student(
            args, docs, data, half_a, current_labels, audit_set, rel2id, tokenizer,
            seed=seed_a,
            total_updates=student_total_updates,
            updates_per_epoch=student_updates_per_epoch,
            pool_hash=pool_hash,
            init_checkpoint=args.init_checkpoint,
        )
        student_b, hist_b, _, _, _, _, _, _ = _train_atlop_student(
            args, docs, data, half_b, current_labels, audit_set, rel2id, tokenizer,
            seed=seed_b,
            total_updates=student_total_updates,
            updates_per_epoch=student_updates_per_epoch,
            pool_hash=pool_hash,
            init_checkpoint=args.init_checkpoint,
        )
        # Strict cross-prediction: student A scores half B, student B scores half A.
        oof_logits = {}
        oof_logits.update(_predict_logits_for_indices(student_a, data, half_b, args))
        oof_logits.update(_predict_logits_for_indices(student_b, data, half_a, args))

        precision, recall, rate_source = _estimate_cast_rates(
            oof_logits, data, docs, audit, props, rel2id,
            model_a=student_a, model_b=student_b, tokenizer=tokenizer,
            args=args, validation=validation,
        )
        rates = cast_sampling_rates(precision, recall, beta=args.cast_beta)

        next_labels = []
        added_positives = 0
        for idx in range(len(docs)):
            logits = oof_logits[idx]
            vis = visible_labels[idx]
            is_audited = idx in audit_set
            audited_mask = torch.full((len(logits),), is_audited, dtype=torch.bool)
            doc_seed = int(
                hashlib.sha256(
                    f"cast:{args.seed}:{round_idx}:{docs[idx]['doc_id']}".encode()
                ).hexdigest()[:8],
                16,
            )
            gen = torch.Generator().manual_seed(doc_seed)
            pseudo = cast_pseudo_labels(
                logits, vis, precision, recall,
                beta=args.cast_beta,
                audited=audited_mask,
                generator=gen,
                max_pred_per_pair=args.max_pred_per_pair,
            )
            added_positives += int((pseudo[:, 1:].bool() & ~vis[:, 1:].bool()).sum().item())
            next_labels.append(pseudo)
        current_labels = next_labels
        round_summaries.append(
            {
                "round": round_idx + 1,
                "rate_source": rate_source,
                "student_a_final_loss": hist_a[-1]["train_loss"],
                "student_b_final_loss": hist_b[-1]["train_loss"],
                "mean_precision": float(precision.mean().item()),
                "mean_recall": float(recall.mean().item()),
                "mean_sampling_rate": float(rates.mean().item()),
                "added_pseudo_positives": added_positives,
            }
        )
        del student_a, student_b

    # Train the final full-pool student using the cross-labeled CAST pseudo-labels
    # (and exact revised labels on all audited documents).
    probe_model = new_atlop_model(args, rel2id)
    _, _, encoder_lr, warmup = build_optimizer(probe_model, args, final_total_updates)
    emb_size, block_size = probe_model.emb_size, probe_model.block_size
    del probe_model

    config = _base_config(
        args, docs, audit, props, rel2id,
        pool_hash=pool_hash,
        init_hash=init_hash,
        manifest_path=manifest_path,
        total_updates=final_total_updates,
        encoder_lr=encoder_lr,
        warmup=warmup,
        extra={
            "cast_rounds": args.cast_rounds,
            "cast_beta": args.cast_beta,
            "cast_half_sizes": [len(half_a), len(half_b)],
            "cast_round_summaries": round_summaries,
            "emb_size": emb_size,
            "block_size": block_size,
        },
    )
    experiment.save_json(output_dir / "config.json", config)

    model, history, best_epoch, evaluation, update, _, _, _ = _train_atlop_student(
        args, docs, data, list(range(len(docs))), current_labels, audit_set, rel2id, tokenizer,
        seed=args.seed,
        total_updates=final_total_updates,
        updates_per_epoch=full_updates_per_epoch,
        pool_hash=pool_hash,
        init_checkpoint=args.init_checkpoint,
        validation=validation,
        output_dir=output_dir,
        config=config,
    )
    if history:
        history[0]["cast_rounds"] = round_summaries
        experiment.save_json(output_dir / "history.json", history)

    _finalize_metrics(
        model, output_dir, config, tokenizer, rel2id, args,
        best_epoch=best_epoch, update=update, t_start=t_start,
        evaluation=evaluation, validation=validation,
    )
    return model


# ---------------------------------------------------------------------------
# 3. LogicST Runner (EMNLP 2024 — Confidence + Logic-Rule Self-Training)
# ---------------------------------------------------------------------------

def _extract_visible_facts(docs, audit_set, rel2id):
    """Project documents strictly to visible (h, t, rel_id) facts for rule mining."""
    facts_by_doc = []
    for idx, doc in enumerate(docs):
        labels = doc["rev_labels"] if idx in audit_set else doc["orig_labels"]
        doc_facts = []
        for item in labels:
            rel = rel2id[item["r"]]
            h, t = int(item["h"]), int(item["t"])
            if rel >= 1 and h != t:
                doc_facts.append((h, t, rel))
        facts_by_doc.append(doc_facts)
    return facts_by_doc


def run_logicst(args):
    """Train LogicST confidence + logic-rule self-training on 0% or matched paired budget."""
    args.variant = "logicst"
    experiment.seed_everything(args.seed)
    device = torch.device(args.device)
    t_start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    docs, props, manifest_path = load_training_pool(args)
    pool_hash = experiment.digest(experiment.original_pool(docs))
    validation = _primary_validation(args)

    mode = "orig" if not props else "paired"
    data = experiment.dataset(docs, tokenizer, rel2id, args, mode)
    audit = [i for i, doc in enumerate(docs) if int(doc["doc_id"]) in props]
    audit_set = set(audit)

    # Mine logic rules strictly from visible labels (zero leakage).
    visible_facts = _extract_visible_facts(docs, audit_set, rel2id)
    rules = mine_logic_rules(
        visible_facts,
        min_support=args.min_rule_support,
        min_confidence=args.min_rule_confidence,
    )
    rule_kind_counts = Counter(rule.kind for rule in rules)

    model = new_atlop_model(args, rel2id)
    init_hash = None
    if args.init_checkpoint is not None:
        init_hash = load_warm_start(
            model, args.init_checkpoint, pool_hash, rel2id, allow_head_mismatch=False,
        )

    updates_per_epoch = math.ceil(len(docs) / args.grad_accum)
    total_updates = args.max_updates or args.epochs * updates_per_epoch
    warmup_epochs = args.logic_warmup_epochs
    if warmup_epochs is None:
        warmup_epochs = 0 if args.init_checkpoint is not None else (
            1 if total_updates > updates_per_epoch else 0
        )

    optimizer, scheduler, encoder_lr, warmup = build_optimizer(model, args, total_updates)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _base_config(
        args, docs, audit, props, rel2id,
        pool_hash=pool_hash,
        init_hash=init_hash,
        manifest_path=manifest_path,
        total_updates=total_updates,
        encoder_lr=encoder_lr,
        warmup=warmup,
        extra={
            "num_rules": len(rules),
            "rule_kind_counts": dict(rule_kind_counts),
            "logic_warmup_epochs": warmup_epochs,
            "emb_size": model.emb_size,
            "block_size": model.block_size,
        },
    )
    (output_dir / "metrics.json").unlink(missing_ok=True)
    experiment.save_json(output_dir / "config.json", config)

    visible_labels = [
        data[i]["rev_labels"].clone() if i in audit_set else data[i]["orig_labels"].clone()
        for i in range(len(docs))
    ]
    margin_bank = torch.zeros(len(rel2id) - 1, dtype=torch.float32)
    indices = list(range(len(docs)))
    rng = random.Random(args.seed)
    history = []
    best_score = -math.inf
    best_epoch = None
    evaluation = None
    update = 0
    epoch_idx = 0

    while update < total_updates:
        diag_stats = {
            "diagnosed": False,
            "total_flips": 0,
            "added_positives": 0,
            "unresolved_conflicts": 0,
        }
        if epoch_idx >= warmup_epochs:
            diag_epoch = epoch_idx - warmup_epochs
            epoch_labels = []
            model.eval()
            with torch.inference_mode():
                for idx in range(len(docs)):
                    vis = visible_labels[idx]
                    is_audited = idx in audit_set
                    if is_audited:
                        diag = logicst_diagnose(
                            torch.zeros_like(vis), data[idx]["hts"], vis, rules, audited=True,
                        )
                        epoch_labels.append(diag.labels)
                        continue
                    batch = experiment.microbatch(data, idx)
                    logits = experiment.forward(model, batch, args, bf16=False)["logits"].float().cpu()
                    update_margin_bank(margin_bank, logits, update_weight=args.margin_ema)
                    diag = logicst_diagnose(
                        logits,
                        batch["hts"][0],
                        vis,
                        rules,
                        audited=False,
                        margin_bank=margin_bank,
                        tau=args.logic_tau,
                        gamma=args.logic_gamma,
                        epoch=diag_epoch,
                        beam_width=args.beam_width,
                        max_flips=args.max_flips,
                    )
                    diag_stats["total_flips"] += len(diag.flips)
                    diag_stats["added_positives"] += int(
                        (diag.labels[:, 1:].bool() & ~vis[:, 1:].bool()).sum().item()
                    )
                    diag_stats["unresolved_conflicts"] += diag.unresolved_conflicts
                    epoch_labels.append(diag.labels)
            diag_stats["diagnosed"] = True
        else:
            epoch_labels = visible_labels

        model.train()
        epoch_start = update
        batch_losses, grad_norms = [], []
        while update < min(epoch_start + updates_per_epoch, total_updates):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                idx = _sample_doc_index(rng, indices, audit_set, args.audit_oversample)
                batch = experiment.microbatch(data, idx)
                if not batch["num_pairs"][0]:
                    continue
                logits = experiment.forward(model, batch, args, bf16=True)["logits"].float()
                if epoch_idx < warmup_epochs:
                    update_margin_bank(margin_bank, logits.detach().cpu(), update_weight=args.margin_ema)
                target = epoch_labels[idx].to(device)
                loss = at_loss(logits, target)
                (loss / args.grad_accum).backward()
                batch_losses.append(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True,
            )
            grad_norms.append(norm.detach())
            optimizer.step()
            scheduler.step()
            update += 1

        epoch_idx += 1
        record = {
            "epoch": epoch_idx,
            "updates": update,
            "train_loss": torch.stack(batch_losses).mean().item() if batch_losses else 0.0,
            "mean_grad_norm": torch.stack(grad_norms).mean().item(),
            "max_grad_norm": torch.stack(grad_norms).max().item(),
            "logic_diagnosis": diag_stats,
        }
        if validation is not None and (not args.select_last or update == total_updates):
            preds, dev_metrics = experiment.score_predictions(
                model, *validation, tokenizer, rel2id, args,
            )
            record["dev"] = dev_metrics
            if args.select_last or dev_metrics["f1"] > best_score:
                best_score = dev_metrics["f1"]
                best_epoch = record["epoch"]
                evaluation = (preds, dev_metrics)
                _save_checkpoint(output_dir, "best.pt", model, config, update)
        history.append(record)
        experiment.save_json(output_dir / "history.json", history)

    if evaluation is None:
        best_epoch = len(history)
        _save_checkpoint(output_dir, "best.pt", model, config, update)
    _finalize_metrics(
        model, output_dir, config, tokenizer, rel2id, args,
        best_epoch=best_epoch, update=update, t_start=t_start,
        evaluation=evaluation, validation=validation,
    )
    return model


# ---------------------------------------------------------------------------
# 4. Leak-Free Active Audit Manifest Builder (Active-HT & DOREMI)
# ---------------------------------------------------------------------------

def _enable_mc_dropout_only(model):
    """Set model to eval mode while enabling Dropout layers for MC-dropout scoring."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def _mc_dropout_logits(model, batch, doc_id, seed, mc_passes, args):
    """Run T deterministic stochastic forward passes for one document."""
    _enable_mc_dropout_only(model)
    doc_seed = int(
        hashlib.sha256(f"active_mc:{seed}:{doc_id}".encode()).hexdigest()[:8],
        16,
    )
    passes = []
    with torch.inference_mode():
        for step in range(mc_passes):
            torch.manual_seed(doc_seed + step)
            logits = experiment.forward(model, batch, args, bf16=False)["logits"].float().cpu().numpy()
            passes.append(logits)
    return np.stack(passes, axis=0)


def _format_active_ht_manifest(raw_manifest, track, *, pi_min_required, metadata):
    """Format active_ht manifest for 100% compatibility with src/train.py.

    Each entry's `folds` list contains one cell per (fold, stratum) with exact
    `pi_d` and `doc_ids`, so `src/train.py`'s
      `{doc_id: fold["pi_d"] for fold in entry["folds"] for doc_id in fold["doc_ids"]}`
    recovers the exact Horvitz-Thompson inclusion probability for every audited doc.
    The grouped 5-fold structure is also preserved in `fold_strata`.
    """
    seeds_out = {}
    for seed_key, budgets in raw_manifest["seeds"].items():
        budget_out = {}
        for budget_key, entry in budgets.items():
            flat_folds = []
            for fold_obj in entry["folds"]:
                fold_id = fold_obj["fold"]
                for cell in fold_obj["strata"]:
                    flat_folds.append(
                        {
                            "fold": fold_id,
                            "stratum": cell["stratum"],
                            "N_k": cell["N_s"],
                            "n_k": cell["n_s"],
                            "N_s": cell["N_s"],
                            "n_s": cell["n_s"],
                            "pi_d": cell["pi_d"],
                            "w_d": cell["w_d"],
                            "doc_ids": list(cell["doc_ids"]),
                        }
                    )
            pi_map = {str(k): float(v) for k, v in entry["pi_d"].items()}
            w_map = {
                str(k): (None if v is None else float(v))
                for k, v in entry["w_d"].items()
            }
            observed_pi_min = min(pi_map.values()) if entry["available"] and pi_map else 0.0
            if entry["available"]:
                if observed_pi_min <= 0 or observed_pi_min < pi_min_required:
                    raise ValueError(
                        f"active_ht budget {budget_key} has pi_min={observed_pi_min:.6g} "
                        f"< required {pi_min_required:.6g}"
                    )
            budget_out[budget_key] = {
                "seed": entry["seed"],
                "available": entry["available"],
                "n_total": entry["n_total"],
                "n_train": entry["n_train"],
                "pi_min": observed_pi_min,
                "doc_ids": list(entry["doc_ids"]),
                "pi_d": pi_map,
                "w_d": w_map,
                "folds": flat_folds,
                "fold_strata": entry["folds"],
            }
        seeds_out[seed_key] = budget_out
    return {
        track: {
            "design": "active_ht",
            "paid_dev_ids": list(raw_manifest["paid_dev_ids"]),
            "train_pool_ids": list(raw_manifest["train_pool_ids"]),
            "metadata": metadata,
            "seeds": seeds_out,
        }
    }


def _format_doremi_manifest(raw_manifest, track, doc_fold_by_id, metadata):
    """Format DOREMI top-n manifest for 100% compatibility with src/train.py."""
    fold_pool_counts = Counter(doc_fold_by_id[d] for d in raw_manifest["train_pool_ids"])
    all_folds = sorted(fold_pool_counts)
    seeds_out = {}
    for seed_key, budgets in raw_manifest["seeds"].items():
        budget_out = {}
        for budget_key, entry in budgets.items():
            doremi = entry["doremi"]
            ranked_ids = list(doremi["doc_ids"])
            selected_by_fold = defaultdict(list)
            for doc_id in ranked_ids:
                selected_by_fold[doc_fold_by_id[doc_id]].append(doc_id)
            folds = []
            for fold_id in all_folds:
                ids = sorted(selected_by_fold[fold_id])
                folds.append(
                    {
                        "fold": fold_id,
                        "N_k": fold_pool_counts[fold_id],
                        "n_k": len(ids),
                        "pi_d": 1.0 if ids else 0.0,
                        "doc_ids": ids,
                    }
                )
            pi_map = {str(k): float(v) for k, v in doremi["pi_d"].items()}
            zero_count = sum(1 for v in doremi["pi_d"].values() if v == 0.0)
            budget_out[budget_key] = {
                "seed": entry["seed"],
                "available": entry["available"],
                "n_total": entry["n_total"],
                "n_train": entry["n_train"],
                "zero_inclusion_count": zero_count,
                "doc_ids": sorted(ranked_ids),
                "ranked_doc_ids": ranked_ids,
                "pi_d": pi_map,
                "folds": folds,
            }
        seeds_out[seed_key] = budget_out
    return {
        track: {
            "design": "doremi",
            "paid_dev_ids": list(raw_manifest["paid_dev_ids"]),
            "train_pool_ids": list(raw_manifest["train_pool_ids"]),
            "metadata": metadata,
            "seeds": seeds_out,
        }
    }


def build_active_manifests(args):
    """Score the original-label training pool with a frozen 0%-revision atlop_orig
    checkpoint and emit leak-free `active_ht` and `doremi` audit manifests.
    """
    if len(args.checkpoint) < 2 and args.mc_passes < 2:
        raise ValueError("--mc-passes must be at least 2 when scoring with a single checkpoint")
    experiment.seed_everything(args.seed)

    track = _track_name(args.dev_track)
    base_manifest = experiment.read_json(args.data_dir / "audit_manifests.json")[track]
    paid_dev = (
        set(map(int, base_manifest["paid_dev_ids"]))
        if track == "audit_split_dev"
        else set()
    )

    # Immediately project paired_train.json to original-label-only records so
    # rev_labels is NEVER read or held in memory before or during selection.
    raw_docs = experiment.read_json(args.data_dir / "paired_train.json")
    pool_orig_docs = [
        {k: v for k, v in doc.items() if k != "rev_labels"}
        for doc in raw_docs
        if int(doc["doc_id"]) not in paid_dev
    ]
    paid_dev_meta = [
        {"doc_id": int(doc["doc_id"]), "fold": int(doc["fold"])}
        for doc in raw_docs
        if int(doc["doc_id"]) in paid_dev
    ]
    del raw_docs

    pool_hash = experiment.digest(pool_orig_docs)
    rel2id = load_rel2id(args.data_dir / "rel2id.json")

    # Verify the scoring checkpoint is a frozen 0%-revision atlop_orig model.
    checkpoint_paths = list(args.checkpoint)
    ckpt_hashes = []
    models = []
    ckpt_config = None
    for ckpt_path in checkpoint_paths:
        state, file_hash = experiment.load_original_checkpoint(
            ckpt_path, pool_hash, rel2id, require_no_revisions=True,
        )
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ckpt_config = raw_ckpt["config"]
        del raw_ckpt
        model_args = copy(args)
        if not getattr(model_args, "model_name_or_path", None):
            model_args.model_name_or_path = ckpt_config["model_name_or_path"]
        model_args.max_seq_length = getattr(
            args, "max_seq_length", None
        ) or ckpt_config["max_seq_length"]
        model_args.emb_size = ckpt_config.get("emb_size", getattr(args, "emb_size", 768))
        model_args.block_size = ckpt_config.get("block_size", getattr(args, "block_size", 64))
        model_args.grad_checkpointing = False
        model = new_atlop_model(model_args, rel2id)
        model.load_state_dict(state, strict=True)
        models.append(model)
        ckpt_hashes.append(file_hash)

    score_args = copy(args)
    if not getattr(score_args, "model_name_or_path", None):
        score_args.model_name_or_path = ckpt_config["model_name_or_path"]
    score_args.max_seq_length = getattr(
        args, "max_seq_length", None
    ) or ckpt_config["max_seq_length"]
    tokenizer = AutoTokenizer.from_pretrained(score_args.model_name_or_path)

    # Relation frequencies computed strictly from original labels in the training pool.
    rel_counts = Counter(
        label["r"] for doc in pool_orig_docs for label in doc["orig_labels"]
    )
    rel_freqs = np.zeros(len(rel2id), dtype=np.float64)
    for pid, count in rel_counts.items():
        if pid in rel2id:
            rel_freqs[rel2id[pid]] = count

    data = DocREDataset(
        pool_orig_docs, tokenizer, rel2id, label_mode="orig",
        max_seq_length=score_args.max_seq_length,
    )

    scored_pool = []
    use_ensemble = len(models) >= 2
    if use_ensemble:
        for model in models:
            model.eval()
    for index, doc in enumerate(pool_orig_docs):
        batch = experiment.microbatch(data, index)
        doc_id = int(doc["doc_id"])
        if use_ensemble:
            with torch.inference_mode():
                teacher_logits = np.stack(
                    [
                        experiment.forward(m, batch, score_args, bf16=False)["logits"]
                        .float().cpu().numpy()
                        for m in models
                    ],
                    axis=0,
                )
        else:
            teacher_logits = _mc_dropout_logits(
                models[0], batch, doc_id, args.seed, args.mc_passes, score_args,
            )
        scores = score_document(
            teacher_logits,
            batch["pair_meta"][0],
            batch["orig_labels"][0],
            rel_freqs,
            top_k=args.top_k,
            cross_weight=args.cross_weight,
            tail_weight=args.tail_weight,
        )
        scored_pool.append(
            {
                "doc_id": doc_id,
                "fold": int(doc["fold"]),
                "active_score": float(scores["active_score"]),
                "doremi_score": float(scores["doremi_score"]),
            }
        )

    # Pass finite placeholders for paid_dev_ids solely so build_active_audit_manifests
    # computes identical total-population budgets while excluding paid_dev BEFORE stratification.
    scored_with_placeholders = list(scored_pool) + [
        {
            "doc_id": item["doc_id"],
            "fold": item["fold"],
            "active_score": 0.0,
            "doremi_score": 0.0,
        }
        for item in paid_dev_meta
    ]
    raw_manifest = build_active_audit_manifests(
        scored_with_placeholders,
        budgets=args.budgets,
        seeds=args.seeds,
        paid_dev_ids=sorted(paid_dev),
    )

    metadata = {
        "dev_track": args.dev_track,
        "track": track,
        "original_pool_sha256": pool_hash,
        "checkpoint_paths": [str(p) for p in checkpoint_paths],
        "checkpoint_sha256": ckpt_hashes,
        "scoring_mode": "multi_checkpoint" if use_ensemble else f"mc_dropout_{args.mc_passes}",
        "mc_passes": args.mc_passes if not use_ensemble else len(models),
        "seed": args.seed,
        "top_k": args.top_k,
        "cross_weight": args.cross_weight,
        "tail_weight": args.tail_weight,
        "pi_min_required": args.pi_min,
        "n_train_pool": len(pool_orig_docs),
        "n_paid_dev": len(paid_dev),
    }
    doc_fold_by_id = {int(doc["doc_id"]): int(doc["fold"]) for doc in pool_orig_docs}
    active_ht_manifest = _format_active_ht_manifest(
        raw_manifest, track, pi_min_required=args.pi_min, metadata=metadata,
    )
    doremi_manifest = _format_doremi_manifest(
        raw_manifest, track, doc_fold_by_id, metadata=metadata,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    active_path = output_dir / "active_ht_manifest.json"
    doremi_path = output_dir / "doremi_manifest.json"
    scores_path = output_dir / "doc_scores.json"
    experiment.save_json(active_path, active_ht_manifest)
    experiment.save_json(doremi_path, doremi_manifest)
    experiment.save_json(
        scores_path,
        {"metadata": metadata, "scores": sorted(scored_pool, key=lambda r: r["doc_id"])},
    )
    return {
        "active_ht_manifest": active_path,
        "doremi_manifest": doremi_path,
        "doc_scores": scores_path,
    }


# ---------------------------------------------------------------------------
# 5. Baseline Checkpoint Evaluator
# ---------------------------------------------------------------------------

def evaluate_baseline(args):
    """Evaluate any saved baseline (p3m, cast, logicst, or atlop) checkpoint."""
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if args.dev_track is None:
        args.dev_track = config["dev_track"]
    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    if config["rel2id"] != rel2id:
        raise ValueError("Checkpoint uses a different relation ID mapping")

    eval_args = copy(args)
    for key in ("model_name_or_path", "max_seq_length", "variant", "max_pred_per_pair"):
        setattr(eval_args, key, config[key])
    eval_args.emb_size = config.get("emb_size", 768)
    eval_args.block_size = config.get("block_size", 64)
    eval_args.dropout_rate = config.get("dropout_rate", 0.2)
    eval_args.grad_checkpointing = False
    eval_args.bf16 = False

    split = args.eval_split or (
        "audit_split_dev" if eval_args.dev_track == "audit_split_dev" else "dev_clean_499"
    )
    gold, aligned = evaluation_split_data(eval_args, split)
    tokenizer = AutoTokenizer.from_pretrained(eval_args.model_name_or_path)
    model = (
        new_p3m_model(eval_args, rel2id)
        if config["variant"] == "p3m"
        else new_atlop_model(eval_args, rel2id)
    )
    model.load_state_dict(checkpoint["model"])
    del checkpoint

    preds, metrics = experiment.score_predictions(
        model, gold, aligned, tokenizer, rel2id, eval_args,
    )
    metrics.update(
        eval_split=split,
        checkpoint_sha256=experiment.file_digest(args.checkpoint),
        gold_sha256=experiment.digest(gold),
    )
    output_dir = Path(args.output_dir or (args.checkpoint.parent / split))
    filename = "test_predictions.json" if split == "test_sealed" else "dev_predictions.json"
    experiment.save_json(output_dir / filename, preds)
    experiment.save_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    return metrics
