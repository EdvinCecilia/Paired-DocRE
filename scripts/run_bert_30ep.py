#!/usr/bin/env python3
"""Fast pre-tokenized, batch_size=4 BERT-base 30-epoch runner (official ATLOP schedule).

Shares corpus splits, manifest IDs, rel2id, ATLOPModel, ATLoss/ATGL/Soft-BCE objectives,
and 5-fold cross-fitted teacher construction with src/train.py, while explicitly enforcing
cased tokenization (do_lower_case=False), encoding 4 documents in parallel per update,
and iterating audit-only baselines/teachers in shuffled passes.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from copy import copy
from itertools import islice
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.baselines.atgl import atgl_loss, dr_atgl_components
from src.data import DocREDataset, collate_docre, load_rel2id
from src.losses import at_loss, decode_atlop, soft_bce_loss
from src.metrics import evaluate_comprehensive
from src.model import ATLOPModel
from src import train as base_train


class CachedDocREDataset:
    """Pre-tokenizes all documents once in RAM (skipping unneeded CPU pair_meta during training)."""

    def __init__(self, docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024):
        raw_ds = DocREDataset(docs, tokenizer, rel2id, label_mode=label_mode, max_seq_length=max_seq_length)
        self.docs = docs
        self.samples = []
        for idx, doc in enumerate(docs):
            input_ids, entity_pos = raw_ds._encode(doc["sents"], doc["vertexSet"])
            hts = [(h, t) for h in range(len(doc["vertexSet"])) for t in range(len(doc["vertexSet"])) if h != t]
            pair_indexes = {pair: row for row, pair in enumerate(hts)}
            orig = rev = None
            if label_mode in {"orig", "paired"}:
                orig = doc.get("orig_labels", doc.get("labels") if label_mode == "orig" else None)
            if label_mode in {"rev", "paired"}:
                rev = doc.get("rev_labels", doc.get("labels") if label_mode == "rev" else None)
            self.samples.append({
                "input_ids": input_ids,
                "entity_pos": entity_pos,
                "hts": hts,
                "orig_labels": raw_ds._labels(orig, pair_indexes),
                "rev_labels": raw_ds._labels(rev, pair_indexes),
                "doc_id": doc.get("doc_id", idx),
                "title": doc["title"],
                "num_pairs": len(hts),
                "pair_meta": None,
                "pad_token_id": tokenizer.pad_token_id,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def batched_forward(model, batch, device, bf16=True):
    amp = bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        result = model(
            batch["input_ids"].to(device, non_blocking=True),
            batch["attention_mask"].to(device, non_blocking=True),
            batch["entity_pos"],
            batch["hts"],
        )
    if result["pair_counts"] != batch["num_pairs"]:
        raise ValueError("Model output pair_counts mismatch")
    return result["logits"].float(), result["pair_counts"]


def split_by_doc(logits, pair_counts):
    return torch.split(logits, pair_counts, dim=0)


@torch.no_grad()
def evaluate_cached(model, gold_docs, aligned_docs, cached_ds, rel2id, args, batch_size=8):
    model.eval()
    device = torch.device(args.device)
    id_to_rel = {index: pid for pid, index in rel2id.items()}
    predictions, probabilities = [], []
    with torch.inference_mode():
        for start in range(0, len(cached_ds), batch_size):
            idxs = list(range(start, min(start + batch_size, len(cached_ds))))
            batch = collate_docre([cached_ds[i] for i in idxs])
            logits, counts = batched_forward(model, batch, device, bf16=False)
            for doc_logits, pairs, title in zip(split_by_doc(logits, counts), batch["hts"], batch["titles"]):
                margins = doc_logits[:, 1:] - doc_logits[:, :1]
                probs = margins.sigmoid().cpu().numpy()
                matrix = decode_atlop(doc_logits, num_labels=len(rel2id), max_pred_per_pair=4)
                for row, rel in matrix[:, 1:].nonzero().cpu().tolist():
                    h, t = pairs[row]
                    predictions.append({
                        "title": title, "h_idx": h, "t_idx": t,
                        "r": id_to_rel[rel + 1], "score": float(probs[row, rel]),
                    })
                probabilities.append(probs)
    metrics = evaluate_comprehensive(
        predictions, gold_docs, aligned_docs,
        base_train.read_json(args.data_dir / "train_facts_orig.json"),
        base_train.read_json(args.data_dir / "train_facts_distant.json"),
        probs=probabilities, rel2id=rel2id,
        train_relation_freqs=base_train.read_json(args.data_dir / "manifest.json").get("train_relation_freqs"),
    )
    return predictions, metrics


def build_optimizer(model, total_updates, encoder_lr=5e-5, head_lr=1e-4, weight_decay=0.01, warmup_ratio=0.06):
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    groups = []
    for is_enc, lr in ((True, encoder_lr), (False, head_lr)):
        for decay in (False, True):
            ps = [p for p in model.parameters() if p.requires_grad and (id(p) in encoder_ids) == is_enc and (p.ndim > 1) == decay]
            if ps:
                groups.append({"params": ps, "lr": lr, "weight_decay": weight_decay if decay else 0.0})
    optimizer = torch.optim.AdamW(groups)
    warmup = math.floor(warmup_ratio * total_updates)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    return optimizer, scheduler, warmup


def compute_doc_loss(variant, doc_logits, target_tensor, *, atgl_alpha=16.5, bce_pos_weight=1.0, is_soft=False):
    if doc_logits.shape[0] == 0:
        return doc_logits.sum()
    if variant == "soft_bce_paired":
        return soft_bce_loss(doc_logits, target_tensor, pos_weight=bce_pos_weight, bounded_margin=False)
    if variant in {"soft_atgl_paired"}:
        return dr_atgl_components(doc_logits, target_tensor, alpha=atgl_alpha, use_bounded=False).sum(-1).mean()
    if variant in {"finetune_atgl", "atlop_oracle_atgl"}:
        return atgl_loss(doc_logits, target_tensor, alpha=atgl_alpha)
    return at_loss(doc_logits, target_tensor)


def build_expected_config(
    args, variant, docs, props, rel2id, *,
    total_updates: int, batch_size: int = 4,
    init_hash=None, imputer_manifest_path: Path = None,
    atgl_alpha: float = 16.5, bce_pos_weight: float = 1.0,
    lambda_g: float = 1.0,
) -> dict:
    """Build the complete 34-field run config shared by train_single_run and verify_completed_run."""
    pool_hash = base_train.digest(base_train.original_pool(docs))
    audit = [i for i, d in enumerate(docs) if d["doc_id"] in props]
    warmup = math.floor(args.warmup_ratio * total_updates)
    vocab_path = Path(args.model_name_or_path) / "vocab.txt"
    vocab_sha = base_train.file_digest(vocab_path) if vocab_path.is_file() else None
    imp_sha = (
        base_train.file_digest(imputer_manifest_path)
        if imputer_manifest_path is not None and imputer_manifest_path.is_file()
        else None
    )
    return {
        "variant": variant,
        "dev_track": "audit_split_dev",
        "budget": args.budget,
        "seed": args.seed,
        "audit_seed": args.audit_seed,
        "model_name_or_path": str(args.model_name_or_path),
        "max_seq_length": args.max_seq_length,
        "max_pred_per_pair": 4,
        "batch_size": batch_size,
        "grad_accum": batch_size,
        "max_updates": total_updates,
        "encoder_lr": args.encoder_lr,
        "head_lr": args.head_lr,
        "warmup_ratio": args.warmup_ratio,
        "warmup_updates": warmup,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "atgl_alpha": atgl_alpha,
        "bce_pos_weight": bce_pos_weight if variant == "soft_bce_paired" else None,
        "lambda_g": lambda_g,
        "bounded_margin": False,
        "select_last": True,
        "bf16": args.bf16,
        "train_docs": len(docs),
        "revised_train_docs": len(audit),
        "audited_train_docs": len(audit),
        "audited_ids": [docs[i]["doc_id"] for i in audit],
        "pi_audit": props,
        "rel2id": rel2id,
        "init_checkpoint_sha256": init_hash,
        "original_pool_sha256": pool_hash,
        "tokenizer_do_lower_case": False,
        "vocab_sha256": vocab_sha,
        "imputer_manifest_sha256": imp_sha,
    }


def train_single_run(
    args, variant, docs, props, cached_data, rel2id, *,
    output_dir: Path, total_updates: int, batch_size: int = 4,
    init_state=None, init_hash=None, save_update: int = None,
    extra_save_updates: dict = None, stop_at_update: int = None,
    imputer_cache: dict = None, imputer_manifest_path: Path = None,
    atgl_alpha: float = 16.5, bce_pos_weight: float = 1.0,
    lambda_g: float = 1.0, eval_bundles: dict = None, eval_every_epochs: int = 0,
):
    base_train.seed_everything(args.seed)
    device = torch.device(args.device)
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = ATLOPModel(
        args.model_name_or_path, num_labels=len(rel2id), grad_checkpointing=False,
    ).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit = [i for i, d in enumerate(docs) if d["doc_id"] in props]
    audit_set = set(audit)
    is_paired = variant in {"soft_atgl_paired", "soft_bce_paired"}
    is_finetune = variant in {"finetune", "finetune_atgl"}
    indices = audit if is_finetune else list(range(len(docs)))

    pairs = [len(d["vertexSet"]) * (len(d["vertexSet"]) - 1) for d in docs]
    mean_pairs = sum(pairs) / len(pairs)
    audit_rate = len(audit) / len(docs)

    optimizer, scheduler, warmup = build_optimizer(
        model, total_updates,
        encoder_lr=args.encoder_lr, head_lr=args.head_lr,
        weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
    )

    updates_per_epoch = math.ceil(len(docs) / batch_size)
    config = build_expected_config(
        args, variant, docs, props, rel2id,
        total_updates=total_updates, batch_size=batch_size,
        init_hash=init_hash, imputer_manifest_path=imputer_manifest_path,
        atgl_alpha=atgl_alpha, bce_pos_weight=bce_pos_weight,
        lambda_g=lambda_g,
    )
    assert config["warmup_updates"] == warmup
    if stop_at_update is None:
        (output_dir / "metrics.json").unlink(missing_ok=True)
        base_train.save_json(output_dir / "config.json", config)
    else:
        base_train.save_json(output_dir / f"config_stop{stop_at_update}.json", config)

    def save_ckpt(name, upd):
        base_train.atomic_write(
            output_dir / name,
            lambda s: torch.save({"model": model.state_dict(), "config": config, "update": upd}, s),
            binary=True,
        )

    rng = random.Random(args.seed)
    audit_rng = random.Random(f"audit:{args.seed}")
    if is_paired:
        unaudited_stream = base_train.shuffled_passes((i for i in range(len(docs)) if i not in audit_set), rng)
        audit_samples = [(i, props[docs[i]["doc_id"]]) for i in audit]
    else:
        doc_stream = base_train.shuffled_passes(indices, rng)

    effective_limit = stop_at_update if stop_at_update is not None else total_updates
    history = []
    update = 0
    while update < effective_limit:
        model.train()
        ep_start = update
        ep_t0 = time.monotonic()
        ep_losses, ep_gnorms = [], []
        while update < min(ep_start + updates_per_epoch, effective_limit):
            optimizer.zero_grad(set_to_none=True)
            if is_paired:
                # 1) Unaudited stream (batch_size docs in one GPU pass).
                # Always run forward pass even when lambda_g == 0.0 so matched controls share
                # the identical forward stream and dropout RNG state; skip only backward.
                u_idxs = list(islice(unaudited_stream, batch_size))
                if u_idxs:
                    u_batch = collate_docre([cached_data[i] for i in u_idxs])
                    u_logits, u_counts = batched_forward(model, u_batch, device, bf16=args.bf16)
                    u_loss = torch.zeros((), device=device)
                    scale_u = lambda_g * (1.0 - audit_rate) / len(u_idxs)
                    for idx_i, d_logits in zip(u_idxs, split_by_doc(u_logits, u_counts)):
                        if pairs[idx_i]:
                            w = pairs[idx_i] / mean_pairs
                            m_d = imputer_cache[docs[idx_i]["doc_id"]].to(device, non_blocking=True)
                            u_loss = u_loss + (scale_u * w) * compute_doc_loss(
                                variant, d_logits, m_d, atgl_alpha=atgl_alpha, bce_pos_weight=bce_pos_weight, is_soft=True
                            )
                    if lambda_g != 0.0:
                        u_loss.backward()
                    u_loss_val = u_loss.detach()
                else:
                    u_loss_val = torch.zeros((), device=device)

                # 2) Audited stream (batch_size docs in one GPU pass)
                a_draws = [audit_rng.choice(audit_samples) for _ in range(batch_size)]
                a_idxs = [i for i, _ in a_draws]
                a_batch = collate_docre([cached_data[i] for i in a_idxs])
                a_logits, a_counts = batched_forward(model, a_batch, device, bf16=args.bf16)
                a_loss = torch.zeros((), device=device)
                scale_a = audit_rate / len(a_draws)
                for (idx_i, pi_i), d_logits in zip(a_draws, split_by_doc(a_logits, a_counts)):
                    if pairs[idx_i]:
                        w = pairs[idx_i] / mean_pairs
                        rev = cached_data[idx_i]["rev_labels"][:, 1:].to(device, non_blocking=True)
                        a_loss = a_loss + (scale_a * w / pi_i) * compute_doc_loss(
                            variant, d_logits, rev, atgl_alpha=atgl_alpha, bce_pos_weight=bce_pos_weight, is_soft=False
                        )
                a_loss.backward()
                ep_losses.append((a_loss.detach() + u_loss_val).item())
            else:
                b_idxs = list(islice(doc_stream, batch_size))
                batch = collate_docre([cached_data[i] for i in b_idxs])
                logits, counts = batched_forward(model, batch, device, bf16=args.bf16)
                total_loss = torch.zeros((), device=device)
                label_key = "orig_labels" if variant == "atlop_orig" else "rev_labels"
                for idx_i, d_logits in zip(b_idxs, split_by_doc(logits, counts)):
                    if pairs[idx_i]:
                        lbl = cached_data[idx_i][label_key].to(device, non_blocking=True)
                        total_loss = total_loss + compute_doc_loss(
                            variant, d_logits, lbl, atgl_alpha=atgl_alpha, bce_pos_weight=bce_pos_weight
                        ) / batch_size
                total_loss.backward()
                ep_losses.append(total_loss.detach().item())

            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            ep_gnorms.append(gnorm.detach().item())
            optimizer.step()
            scheduler.step()
            update += 1
            if save_update is not None and update == save_update:
                save_ckpt("warm_start.pt", update)
            if extra_save_updates and update in extra_save_updates:
                save_ckpt(extra_save_updates[update], update)

        ep_num = len(history) + 1
        rec = {
            "epoch": ep_num,
            "updates": update,
            "train_loss": float(np.mean(ep_losses)),
            "mean_grad_norm": float(np.mean(ep_gnorms)),
            "max_grad_norm": float(np.max(ep_gnorms)),
            "epoch_sec": round(time.monotonic() - ep_t0, 2),
        }
        if eval_bundles and eval_every_epochs > 0 and (ep_num % eval_every_epochs == 0 or update == effective_limit):
            for split_name, (g_docs, a_docs, c_ds) in eval_bundles.items():
                if split_name == "test_sealed" and update != total_updates:
                    continue  # Never peek at sealed test mid-training!
                _, em = evaluate_cached(model, g_docs, a_docs, c_ds, rel2id, args)
                rec[split_name] = {k: round(100.0 * em[k], 2) for k in ("f1", "ign_f1_orig", "precision", "recall", "inter_f1", "long_tail_bottom50_f1", "revised_only_recall") if em.get(k) is not None}
            print(
                f"  [{variant} s{args.seed} ep {ep_num:2d} upd {update:5d}] "
                f"loss={rec['train_loss']:.4f} ({rec['epoch_sec']:.1f}s) "
                + " ".join(f"{k}:F1={rec[k]['f1']:.2f}" for k in eval_bundles if k in rec),
                flush=True,
            )
        else:
            if ep_num in {1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 24, 30} or update == effective_limit:
                print(
                    f"  [{variant} s{args.seed} ep {ep_num:2d} upd {update:5d}] "
                    f"loss={rec['train_loss']:.4f} gnorm={rec['mean_grad_norm']:.2f} ({rec['epoch_sec']:.1f}s)",
                    flush=True,
                )
        history.append(rec)
        hist_name = f"history_stop{stop_at_update}.json" if stop_at_update is not None else "history.json"
        base_train.save_json(output_dir / hist_name, history)

    if stop_at_update is not None:
        return model, {"updates": update, "elapsed_seconds": round(time.monotonic() - t0, 2)}

    save_ckpt("best.pt", update)
    elapsed = time.monotonic() - t0
    peak_mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    summary = {
        "variant": variant,
        "updates": update,
        "elapsed_seconds": round(elapsed, 2),
        "peak_gpu_memory_mb": round(peak_mem / (1024 * 1024), 1),
    }
    if eval_bundles:
        for split_name, (g_docs, a_docs, c_ds) in eval_bundles.items():
            preds, em = evaluate_cached(model, g_docs, a_docs, c_ds, rel2id, args)
            em["eval_split"] = split_name
            em["checkpoint_sha256"] = base_train.file_digest(output_dir / "best.pt")
            em["gold_sha256"] = base_train.digest(g_docs)
            base_train.save_json(output_dir / split_name / ("test_predictions.json" if split_name == "test_sealed" else "dev_predictions.json"), preds)
            base_train.save_json(output_dir / split_name / "metrics.json", em)
            summary[split_name] = {k: round(100.0 * em[k], 2) for k in ("f1", "ign_f1_orig", "precision", "recall", "inter_f1", "long_tail_bottom50_f1", "revised_only_recall") if em.get(k) is not None}
            print(
                f"  >>> FINAL [{variant} s{args.seed} {split_name}] "
                f"F1={100*em['f1']:.2f} Ign={100*em['ign_f1_orig']:.2f} "
                f"P={100*em['precision']:.2f} R={100*em['recall']:.2f} "
                f"Inter={100*em['inter_f1']:.2f} LT50={100*em['long_tail_bottom50_f1']:.2f} "
                f"RevR={100*(em.get('revised_only_recall') or 0):.2f}",
                flush=True,
            )
    base_train.save_json(output_dir / "metrics.json", summary)
    return model, summary


def expected_teacher_meta(args, props, teacher_updates: int, batch_size: int, init_hash: str) -> dict:
    return {
        "budget": args.budget,
        "seed": args.seed,
        "audit_seed": args.audit_seed,
        "teacher_updates": teacher_updates,
        "batch_size": batch_size,
        "init_checkpoint_sha256": init_hash,
        "tokenizer_do_lower_case": False,
        "audited_doc_ids_sha256": hashlib.sha256(json.dumps(sorted(props.keys())).encode("utf-8")).hexdigest(),
    }


LEGACY_V2_MANIFEST_KEYS = ("tokenizer_do_lower_case", "audited_doc_ids_sha256")
LEGACY_V2_CONFIG_KEYS = ("tokenizer_do_lower_case", "vocab_sha256", "imputer_manifest_sha256")


def verify_teacher_cache_manifest(
    cache_dir: Path, docs, expected_meta: dict, *,
    model_path: Path = None, allow_legacy_provenance: bool = False,
) -> bool:
    """Verify teacher cache completeness and metadata.

    By default (allow_legacy_provenance=False), all 8 keys in expected_meta must match
    manifest.json exactly. When allow_legacy_provenance=True, v1 manifests missing only
    tokenizer_do_lower_case/audited_doc_ids_sha256 are verified cryptographically from
    the 5 archived fold configs + fold checkpoints (union of audited_ids, init hash,
    teacher updates, and cased bert-base-cased model path).
    """
    completion = cache_dir / "manifest.json"
    if not (completion.is_file() and all((cache_dir / "docs" / f"{d['doc_id']}.npz").is_file() for d in docs)):
        return False
    saved_meta = json.loads(completion.read_text(encoding="utf-8"))
    mismatches = {}
    legacy_missing = []
    for k, v in expected_meta.items():
        if k in saved_meta:
            if saved_meta[k] != v:
                mismatches[k] = (saved_meta[k], v)
        elif allow_legacy_provenance and k in LEGACY_V2_MANIFEST_KEYS:
            legacy_missing.append(k)
        else:
            mismatches[k] = (None, v)
    if mismatches:
        raise RuntimeError(f"Teacher cache metadata mismatch at {cache_dir}: {mismatches}")
    if legacy_missing:
        # Cryptographically reconstruct missing v2 manifest fields from the 5 fold artifacts.
        fold_union_ids = set()
        expected_model = str(model_path) if model_path is not None else None
        for fold in range(5):
            fdir = cache_dir / "folds" / f"fold_{fold}"
            fcfg_path = fdir / "config.json"
            fckpt_path = fdir / "best.pt"
            if not (fcfg_path.is_file() and fckpt_path.is_file()):
                raise RuntimeError(f"Legacy teacher cache missing fold_{fold} artifacts at {fdir}")
            fcfg = json.loads(fcfg_path.read_text(encoding="utf-8"))
            if fcfg.get("init_checkpoint_sha256") != expected_meta["init_checkpoint_sha256"]:
                raise RuntimeError(f"Legacy fold_{fold} init hash mismatch at {fdir}")
            if fcfg.get("max_updates") != expected_meta["teacher_updates"]:
                raise RuntimeError(f"Legacy fold_{fold} updates mismatch at {fdir}")
            if expected_model is not None and fcfg.get("model_name_or_path") != expected_model:
                raise RuntimeError(f"Legacy fold_{fold} model path mismatch at {fdir}: {fcfg.get('model_name_or_path')}")
            if not str(fcfg.get("model_name_or_path", "")).endswith("bert-base-cased"):
                raise RuntimeError(f"Legacy fold_{fold} is not bert-base-cased at {fdir}")
            try:
                fckpt = torch.load(fckpt_path, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise RuntimeError(f"Legacy fold_{fold} checkpoint unreadable at {fckpt_path}: {exc}") from exc
            if not isinstance(fckpt, dict) or "model" not in fckpt or fckpt.get("update") != expected_meta["teacher_updates"]:
                raise RuntimeError(
                    f"Legacy fold_{fold} checkpoint integrity mismatch at {fckpt_path}: "
                    f"update={fckpt.get('update') if isinstance(fckpt, dict) else type(fckpt).__name__} "
                    f"expected={expected_meta['teacher_updates']}"
                )
            fckpt_cfg = fckpt.get("config")
            if not isinstance(fckpt_cfg, dict):
                raise RuntimeError(f"Legacy fold_{fold} checkpoint missing embedded config dict at {fckpt_path}")
            f_mismatches = {}
            for k, v in fcfg.items():
                nv = {str(pk): pv for pk, pv in v.items()} if k == "pi_audit" and isinstance(v, dict) else v
                cv = fckpt_cfg.get(k)
                ncv = {str(pk): pv for pk, pv in cv.items()} if k == "pi_audit" and isinstance(cv, dict) else cv
                if k not in fckpt_cfg or ncv != nv:
                    f_mismatches[k] = (cv, v)
            del fckpt
            if f_mismatches:
                raise RuntimeError(f"Legacy fold_{fold} checkpoint config differs from config.json at {fdir}: {f_mismatches}")
            fold_union_ids.update(fcfg.get("audited_ids", []))
        recon_sha = hashlib.sha256(json.dumps(sorted(fold_union_ids)).encode("utf-8")).hexdigest()
        if recon_sha != expected_meta["audited_doc_ids_sha256"]:
            raise RuntimeError(
                f"Legacy teacher cache fold audited_ids SHA-256 mismatch at {cache_dir}: "
                f"{recon_sha} != {expected_meta['audited_doc_ids_sha256']}"
            )
    return True


def verify_completed_run(run_dir: Path, expected_cfg: dict, *, allow_legacy_provenance: bool = False) -> bool:
    """Return True iff best.pt, config.json, metrics.json, and any split metrics pass full verification.

    Checks all 34 fields of expected_cfg, inspects best.pt (update count and embedded config
    equality with config.json), and verifies checkpoint_sha256 in every present split metrics file.
    """
    ckpt_path = run_dir / "best.pt"
    cfg_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.json"
    if not (ckpt_path.is_file() and cfg_path.is_file() and metrics_path.is_file()):
        return False
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    # Normalize int/str JSON keys in pi_audit for exact comparison
    def _norm(k, val):
        if k == "pi_audit" and isinstance(val, dict):
            return {str(pk): pv for pk, pv in val.items()}
        return val

    mismatches = {}
    for k, v in expected_cfg.items():
        if k in saved:
            if _norm(k, saved[k]) != _norm(k, v):
                mismatches[k] = (saved[k], v)
        elif allow_legacy_provenance and k in LEGACY_V2_CONFIG_KEYS:
            continue
        else:
            mismatches[k] = (None, v)
    if mismatches:
        raise RuntimeError(f"Saved run config mismatch at {run_dir}: {mismatches}")

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint unreadable at {ckpt_path}: {exc}") from exc
    if not isinstance(ckpt, dict) or "model" not in ckpt or ckpt.get("update") != expected_cfg["max_updates"]:
        raise RuntimeError(
            f"Checkpoint integrity mismatch at {ckpt_path}: "
            f"update={ckpt.get('update') if isinstance(ckpt, dict) else type(ckpt).__name__} "
            f"expected={expected_cfg['max_updates']}"
        )
    ckpt_cfg = ckpt.get("config")
    if not isinstance(ckpt_cfg, dict):
        raise RuntimeError(f"Checkpoint missing valid embedded config dict at {ckpt_path}: got {type(ckpt_cfg).__name__}")
    ckpt_mismatches = {}
    for k in saved:
        if k in ckpt_cfg:
            if _norm(k, ckpt_cfg[k]) != _norm(k, saved[k]):
                ckpt_mismatches[k] = (ckpt_cfg[k], saved[k])
        elif allow_legacy_provenance and k in LEGACY_V2_CONFIG_KEYS:
            continue
        else:
            ckpt_mismatches[k] = (None, saved[k])
    if ckpt_mismatches:
        raise RuntimeError(f"Checkpoint embedded config differs from config.json at {run_dir}: {ckpt_mismatches}")
    del ckpt

    ckpt_sha = base_train.file_digest(ckpt_path)
    for split_name in ("audit_split_dev", "dev_clean_499", "test_sealed"):
        sp_metrics = run_dir / split_name / "metrics.json"
        if sp_metrics.is_file():
            em = json.loads(sp_metrics.read_text(encoding="utf-8"))
            if em.get("checkpoint_sha256") != ckpt_sha:
                raise RuntimeError(
                    f"Split {split_name} checkpoint_sha256 mismatch at {run_dir}: "
                    f"{em.get('checkpoint_sha256')} != {ckpt_sha}"
                )
    return True


def train_fold_teachers_batched(args, docs, props, cached_data, rel2id, init_state, init_hash, cache_dir: Path, teacher_updates: int, batch_size: int = 4):
    """Fit 5 fold-external ATLoss teachers with batch_size=4 and cache soft probabilities."""
    completion = cache_dir / "manifest.json"
    expected_meta = expected_teacher_meta(args, props, teacher_updates, batch_size, init_hash)
    if verify_teacher_cache_manifest(
        cache_dir, docs, expected_meta,
        model_path=args.model_name_or_path,
        allow_legacy_provenance=getattr(args, "allow_legacy_provenance", False),
    ):
        print(f"  [Teachers] Reusing metadata-verified cache at {cache_dir}", flush=True)
        return load_imputer_cache(cache_dir, docs)

    device = torch.device(args.device)
    fold_rates = {}
    t_all = time.monotonic()
    for fold in range(5):
        target_idxs = [i for i, d in enumerate(docs) if d["fold"] == fold]
        source_docs = [d for d in docs if d["doc_id"] in props and d["fold"] != fold]
        source_props = {d["doc_id"]: props[d["doc_id"]] for d in source_docs}
        source_cached = CachedDocREDataset.__new__(CachedDocREDataset)
        source_cached.docs = source_docs
        source_id_set = {d["doc_id"] for d in source_docs}
        source_cached.samples = [cached_data[i] for i, d in enumerate(docs) if d["doc_id"] in source_id_set]

        deleted_s1 = total_s1 = 0
        for s in source_cached.samples:
            obs = s["orig_labels"][:, 1:].bool()
            rev = s["rev_labels"][:, 1:].bool()
            total_s1 += int(obs.sum())
            deleted_s1 += int((obs & ~rev).sum())
        b_del = (deleted_s1 + 0.5) / (total_s1 + 1.0)
        fold_rates[str(fold)] = b_del

        fold_dir = cache_dir / "folds" / f"fold_{fold}"
        t_args = copy(args)
        model, _ = train_single_run(
            t_args, "finetune", source_docs, source_props, source_cached, rel2id,
            output_dir=fold_dir, total_updates=teacher_updates, batch_size=batch_size,
            init_state=init_state, init_hash=init_hash,
        )
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(target_idxs), 8):
                chunk = target_idxs[start:start + 8]
                batch = collate_docre([cached_data[i] for i in chunk])
                logits, counts = batched_forward(model, batch, device, bf16=False)
                for idx_i, d_logits in zip(chunk, split_by_doc(logits, counts)):
                    margin = d_logits[:, 1:] - d_logits[:, :1]
                    m_d = margin.sigmoid().cpu()
                    m_d.masked_fill_(cached_data[idx_i]["orig_labels"][:, 1:].bool(), 1.0 - b_del)
                    base_train.save_npz(cache_dir / "docs" / f"{docs[idx_i]['doc_id']}.npz", m_d=m_d.numpy())
        del model
        torch.cuda.empty_cache()

    audited_samples = [cached_data[i] for i, d in enumerate(docs) if d["doc_id"] in props]
    diag = base_train.audit_teacher_diagnostics(cache_dir, audited_samples)
    base_train.save_json(cache_dir / "diagnostics.json", {**diag, "b_del_by_fold": fold_rates, "elapsed_seconds": round(time.monotonic() - t_all, 1)})
    base_train.save_json(completion, expected_meta)
    print(f"  [Teachers DONE in {time.monotonic()-t_all:.1f}s] s0_auprc={100*(diag['s0_auprc'] or 0):.2f} s0_ratio={100*(diag['s0_ratio'] or 0):.1f}%", flush=True)
    return load_imputer_cache(cache_dir, docs)


def load_imputer_cache(cache_dir: Path, docs):
    out = {}
    for d in docs:
        with np.load(cache_dir / "docs" / f"{d['doc_id']}.npz", allow_pickle=False) as z:
            out[d["doc_id"]] = torch.from_numpy(z["m_d"].astype(np.float32))
    return out


def evaluate_saved_run(args, run_dir: Path, rel2id, eval_bundles: dict, tag: str):
    """Evaluate an already-trained locked checkpoint on missing splits (e.g. test_sealed)."""
    device = torch.device(args.device)
    ckpt_path = run_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ATLOPModel(
        args.model_name_or_path, num_labels=len(rel2id), grad_checkpointing=False,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    summary = base_train.read_json(run_dir / "metrics.json") if (run_dir / "metrics.json").is_file() else {}
    ckpt_sha = base_train.file_digest(ckpt_path)
    for split_name, (g_docs, a_docs, c_ds) in eval_bundles.items():
        sp_metrics_path = run_dir / split_name / "metrics.json"
        gold_sha = base_train.digest(g_docs)
        if sp_metrics_path.is_file():
            existing = base_train.read_json(sp_metrics_path)
            if existing.get("checkpoint_sha256") != ckpt_sha or existing.get("gold_sha256") != gold_sha:
                raise RuntimeError(
                    f"Existing split metrics hash mismatch for {run_dir}/{split_name}: "
                    f"ckpt=({existing.get('checkpoint_sha256')} vs {ckpt_sha}), "
                    f"gold=({existing.get('gold_sha256')} vs {gold_sha})"
                )
            continue
        preds, em = evaluate_cached(model, g_docs, a_docs, c_ds, rel2id, args)
        em["eval_split"] = split_name
        em["checkpoint_sha256"] = ckpt_sha
        em["gold_sha256"] = gold_sha
        base_train.save_json(run_dir / split_name / ("test_predictions.json" if split_name == "test_sealed" else "dev_predictions.json"), preds)
        base_train.save_json(run_dir / split_name / "metrics.json", em)
        summary[split_name] = {k: round(100.0 * em[k], 2) for k in ("f1", "ign_f1_orig", "precision", "recall", "inter_f1", "long_tail_bottom50_f1", "revised_only_recall") if em.get(k) is not None}
        print(
            f"  >>> BLIND-EVAL [{tag} {split_name}] "
            f"F1={100*em['f1']:.2f} Ign={100*em['ign_f1_orig']:.2f} "
            f"P={100*em['precision']:.2f} R={100*em['recall']:.2f} "
            f"Inter={100*em['inter_f1']:.2f} LT50={100*em['long_tail_bottom50_f1']:.2f} "
            f"RevR={100*(em.get('revised_only_recall') or 0):.2f}",
            flush=True,
        )
    base_train.save_json(run_dir / "metrics.json", summary)
    del model, ckpt
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["bench1ep", "oracle_check", "s1337_dev_select", "s1337_route_ab", "full_suite", "eval_sealed_test", "verify_archive"], required=True)
    p.add_argument("--allow-legacy-provenance", action="store_true", default=False,
                   help="Verify legacy v1 archived caches/configs via fold provenance and 31 core config keys.")
    p.add_argument("--seeds", type=int, nargs="+", default=[1337, 2027])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.10, 0.05])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warm-epochs", type=int, default=24)
    p.add_argument("--finetune-epochs", type=int, default=6)
    p.add_argument("--teacher-updates", type=int, default=1448)
    p.add_argument("--paired-alpha", type=float, default=12.0)
    p.add_argument("--alphas", type=float, nargs="+", default=[8.0, 12.0, 16.5])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--encoder-lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/processed")
    p.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data/raw")
    p.add_argument("--model-name-or-path", type=str, default="bert-base-cased")
    p.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs/bert_30ep_cased")
    args = p.parse_args()
    args.dev_track = "audit_split_dev"
    args.eval_split = "test_sealed"

    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, local_files_only=Path(args.model_name_or_path).exists(), do_lower_case=False)
    assert tokenizer.tokenize("Barack Obama") == ["Barack", "Obama"], f"Cased tokenizer check failed: {tokenizer.tokenize('Barack Obama')}"
    print("Verified cased BERT tokenizer (do_lower_case=False).", flush=True)

    if args.mode == "verify_archive":
        # Pure CPU read-only provenance & checkpoint integrity audit of all archived 30ep runs.
        verified_teachers = 0
        verified_runs = 0
        updates_per_epoch = math.ceil(2895 / args.batch_size)
        full_updates = args.epochs * updates_per_epoch
        ft_updates = args.finetune_epochs * updates_per_epoch

        # Verify ep8 diagnostic teacher cache on s1337 if present
        ep8_warm = args.out_root / "s1337" / "atlop_orig" / "warm_start_ep8.pt"
        ep8_tdir = args.out_root / "s1337" / "_b10_ep8_diag" / "audit_teachers"
        if ep8_warm.is_file() and ep8_tdir.is_dir():
            args.seed = args.audit_seed = 1337
            args.budget = 0.10
            d10, p10 = base_train.training_pool(args, "soft_atgl_paired")
            exp_ep8 = expected_teacher_meta(args, p10, updates_per_epoch, args.batch_size, base_train.file_digest(ep8_warm))
            assert verify_teacher_cache_manifest(ep8_tdir, d10, exp_ep8, model_path=args.model_name_or_path, allow_legacy_provenance=True)
            verified_teachers += 1

        for seed in args.seeds:
            args.seed = args.audit_seed = seed
            s_root = args.out_root / f"s{seed}"
            # 100% Oracle ATLoss & ATGL
            args.budget = 1.0
            odocs, oprops = base_train.training_pool(args, "atlop_oracle")
            for name, var, alpha in (("atlop_oracle", "atlop_oracle", 16.5), ("atlop_oracle_atgl", "atlop_oracle_atgl", 16.5)):
                exp_c = build_expected_config(args, var, odocs, oprops, rel2id, total_updates=full_updates, batch_size=args.batch_size, atgl_alpha=alpha)
                assert verify_completed_run(s_root / name, exp_c, allow_legacy_provenance=True), f"Missing {s_root / name}"
                verified_runs += 1
            # 0% Original ATLOP
            args.budget = 0.0
            zdocs, zprops = base_train.training_pool(args, "atlop_orig")
            exp_z = build_expected_config(args, "atlop_orig", zdocs, zprops, rel2id, total_updates=full_updates, batch_size=args.batch_size, atgl_alpha=16.5)
            assert verify_completed_run(s_root / "atlop_orig", exp_z, allow_legacy_provenance=True), f"Missing {s_root / 'atlop_orig'}"
            verified_runs += 1

            warm_path = s_root / "atlop_orig" / f"warm_start_ep{args.warm_epochs}.pt"
            if not warm_path.is_file() and args.warm_epochs == 24:
                warm_path = s_root / "atlop_orig" / "warm_start.pt"
            init_hash = base_train.file_digest(warm_path)

            for budget in args.budgets:
                args.budget = budget
                b_tag = f"b{int(round(budget * 100))}"
                b_root = s_root / b_tag
                docs, props = base_train.training_pool(args, "soft_atgl_paired")

                t_cache = b_root / "audit_teachers"
                exp_t = expected_teacher_meta(args, props, args.teacher_updates, args.batch_size, init_hash)
                assert verify_teacher_cache_manifest(t_cache, docs, exp_t, model_path=args.model_name_or_path, allow_legacy_provenance=True), f"Teacher cache failed: {t_cache}"
                verified_teachers += 1

                run_specs = [
                    ("finetune_atloss", "finetune", 16.5, 1.0, None),
                    ("hard_atgl_a16.5", "finetune_atgl", 16.5, 1.0, None),
                    ("paired_soft_bce_w1", "soft_bce_paired", 12.0, 1.0, t_cache / "manifest.json"),
                ]
                paired_alphas = (8.0, 12.0, 16.5) if b_tag == "b10" else (12.0,)
                for a in paired_alphas:
                    run_specs.append((f"paired_soft_atgl_a{a:g}", "soft_atgl_paired", a, 1.0, t_cache / "manifest.json"))
                for name, var, alpha, bce_w, imp_path in run_specs:
                    exp_c = build_expected_config(
                        args, var, docs, props, rel2id,
                        total_updates=ft_updates, batch_size=args.batch_size,
                        init_hash=init_hash, imputer_manifest_path=imp_path,
                        atgl_alpha=alpha, bce_pos_weight=bce_w, lambda_g=1.0,
                    )
                    assert verify_completed_run(b_root / name, exp_c, allow_legacy_provenance=True), f"Missing {b_root / name}"
                    verified_runs += 1

        print(f"ARCHIVE PROVENANCE AUDIT PASSED: {verified_teachers} teacher caches + {verified_runs} completed 30ep runs cryptographically verified (0 errors).", flush=True)
        return

    # Strict separation: training modes NEVER load test_sealed or dev_clean_499;
    # only post-freeze --mode eval_sealed_test loads dev_clean_499 and test_sealed.
    t_prep = time.monotonic()
    eval_bundles = {}
    if args.mode == "eval_sealed_test":
        splits_to_load = ("audit_split_dev", "dev_clean_499", "test_sealed")
    elif args.mode == "bench1ep":
        splits_to_load = ("dev_clean_499",)
    else:
        splits_to_load = ("audit_split_dev",)
    for split in splits_to_load:
        g_docs, a_docs = base_train.evaluation_data(args, split)
        eval_bundles[split] = (g_docs, a_docs, CachedDocREDataset(g_docs, tokenizer, rel2id, label_mode="rev", max_seq_length=args.max_seq_length))
    print(f"Pre-tokenized eval splits {list(eval_bundles)} in {time.monotonic()-t_prep:.1f}s.", flush=True)

    if args.mode == "eval_sealed_test":
        # Post-freeze blind evaluation only: verify checkpoints exist and evaluate missing splits.
        a_tag = f"{args.paired_alpha:g}"
        for seed in args.seeds:
            s_root = args.out_root / f"s{seed}"
            run_dirs = [
                (s_root / "atlop_orig", f"atlop_orig s{seed}"),
                (s_root / "atlop_oracle", f"atlop_oracle s{seed}"),
                (s_root / "atlop_oracle_atgl", f"atlop_oracle_atgl s{seed}"),
            ]
            for budget in args.budgets:
                b_tag = f"b{int(round(budget * 100))}"
                b_root = s_root / b_tag
                for name in ("finetune_atloss", "hard_atgl_a16.5", f"paired_soft_atgl_a{a_tag}", "paired_soft_bce_w1"):
                    run_dirs.append((b_root / name, f"{name} s{seed} {b_tag}"))
            for run_d, tag in run_dirs:
                if (run_d / "best.pt").is_file():
                    evaluate_saved_run(args, run_d, rel2id, eval_bundles, tag)
                else:
                    print(f"  [SKIP] Missing frozen checkpoint: {run_d / 'best.pt'}", flush=True)
        return

    if args.mode == "s1337_route_ab":
        # Strictly dev-only (audit_split_dev ONLY, ZERO dev_clean_499 / test_sealed!) comparison
        # reusing already-cached warm_start.pt (ep24), warm_start_ep8.pt (ep8), and both teacher caches.
        seed = 1337
        args.seed = args.audit_seed = seed
        args.budget = 0.10
        s_root = args.out_root / f"s{seed}"
        route_root = s_root / "_dev_select_routes"
        updates_per_epoch = math.ceil(2895 / args.batch_size)  # 724
        ft_updates = args.finetune_epochs * updates_per_epoch  # 6ep = 4,344

        docs, props = base_train.training_pool(args, "soft_atgl_paired")
        c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=args.max_seq_length)
        dev_only = {"audit_split_dev": eval_bundles["audit_split_dev"]}

        warm_paths = {
            "ep24": s_root / "atlop_orig" / "warm_start.pt",
            "ep8": s_root / "atlop_orig" / "warm_start_ep8.pt",
        }
        teacher_dirs = {
            "ep24": s_root / "b10" / "audit_teachers",
            "ep8": s_root / "_b10_ep8_diag" / "audit_teachers",
        }
        teacher_caches = {}
        for k, t_dir in teacher_dirs.items():
            w_hash = base_train.file_digest(warm_paths[k])
            t_upd = args.teacher_updates if k == "ep24" else updates_per_epoch
            exp_t = expected_teacher_meta(args, props, t_upd, args.batch_size, w_hash)
            if not verify_teacher_cache_manifest(
                t_dir, docs, exp_t,
                model_path=args.model_name_or_path,
                allow_legacy_provenance=args.allow_legacy_provenance,
            ):
                raise FileNotFoundError(f"Missing verified teacher cache at {t_dir}")
            teacher_caches[k] = load_imputer_cache(t_dir, docs)

        # Priority order:
        # 1) Route A1: ep24 warm-start + ep24 teachers (s0_ratio=56.3%), alpha=12.0 & 16.5 (6ep)
        # 2) Route A2: ep24 student + ep8 teachers (s0_ratio=82.8%), alpha=6.0 & 8.0 (6ep)
        # 3) Route B:  ep8 warm-start + ep8 teachers (s0_ratio=82.8%), alpha=4.0 (6ep)
        plan = [
            ("routeA1_ep24_a12", "ep24", "ep24", 12.0, ft_updates),
            ("routeA1_ep24_a16.5", "ep24", "ep24", 16.5, ft_updates),
            ("routeA2_ep24stud_ep8teach_a6", "ep24", "ep8", 6.0, ft_updates),
            ("routeA2_ep24stud_ep8teach_a8", "ep24", "ep8", 8.0, ft_updates),
            ("routeB_ep8_a4_6ep", "ep8", "ep8", 4.0, ft_updates),
        ]
        for tag, w_key, t_key, alpha, n_upd in plan:
            out_d = route_root / tag
            init_hash = base_train.file_digest(warm_paths[w_key])
            exp_cfg = build_expected_config(
                args, "soft_atgl_paired", docs, props, rel2id,
                total_updates=n_upd, batch_size=args.batch_size,
                init_hash=init_hash, imputer_manifest_path=teacher_dirs[t_key] / "manifest.json",
                atgl_alpha=alpha, lambda_g=1.0,
            )
            if verify_completed_run(out_d, exp_cfg, allow_legacy_provenance=args.allow_legacy_provenance):
                continue
            w_ckpt = torch.load(warm_paths[w_key], map_location="cpu", weights_only=True)
            init_state = w_ckpt["model"]
            del w_ckpt
            print(f"\n=== [s{seed} b10 DEV-ONLY] {tag} (stud={w_key}, teach={t_key}, alpha={alpha:g}, {n_upd} upd) ===", flush=True)
            train_single_run(
                args, "soft_atgl_paired", docs, props, c_data, rel2id,
                output_dir=out_d, total_updates=n_upd, batch_size=args.batch_size,
                init_state=init_state, init_hash=init_hash,
                imputer_cache=teacher_caches[t_key],
                imputer_manifest_path=teacher_dirs[t_key] / "manifest.json",
                atgl_alpha=alpha,
                lambda_g=1.0, eval_bundles=dev_only, eval_every_epochs=2,
            )
            del init_state
            torch.cuda.empty_cache()

        print("\n=== [DEV-ONLY ROUTE A/B SUMMARY on audit_split_dev (29 docs)] ===", flush=True)
        print("  [ref] routeA1_ep24_a8 (last night): F1=65.37 P=69.90 R=61.39 LT50=44.59 RevR=57.54", flush=True)
        for tag, *_ in plan:
            m = base_train.read_json(route_root / tag / "metrics.json").get("audit_split_dev", {})
            print(f"  {tag:32s}: F1={m.get('f1')} P={m.get('precision')} R={m.get('recall')} LT50={m.get('long_tail_bottom50_f1')} RevR={m.get('revised_only_recall')}", flush=True)
        return

    if args.mode == "s1337_dev_select":
        # Strictly zero-leakage Phase 1: ONLY audit_split_dev (29 paid-dev docs) is ever loaded or scored!
        seed = 1337
        args.seed = args.audit_seed = seed
        s_root = args.out_root / f"s{seed}"
        updates_per_epoch = math.ceil(2895 / args.batch_size)  # 724
        full_updates = args.epochs * updates_per_epoch          # 21,720
        warm_updates = args.warm_epochs * updates_per_epoch     # 5,792 (ep 8)
        ft_updates = args.finetune_epochs * updates_per_epoch   # 2,172 (ep 3)

        # Step 1: Pre-memorization warm-start checkpoint at ep 8 (exact prefix of 30ep atlop_orig schedule)
        warm_path = s_root / "atlop_orig" / f"warm_start_ep{args.warm_epochs}.pt"
        if not warm_path.is_file():
            args.budget = 0.0
            orig_docs, orig_props = base_train.training_pool(args, "atlop_orig")
            orig_cached = CachedDocREDataset(orig_docs, tokenizer, rel2id, label_mode="orig", max_seq_length=args.max_seq_length)
            extra = {6 * updates_per_epoch: "warm_start_ep6.pt", warm_updates: warm_path.name}
            print(f"\n=== [s{seed}] Extracting pre-memorization warm_start@{args.warm_epochs}ep ({warm_updates}/{full_updates} upd, dev-only) ===", flush=True)
            train_single_run(
                args, "atlop_orig", orig_docs, orig_props, orig_cached, rel2id,
                output_dir=s_root / "atlop_orig", total_updates=full_updates, batch_size=args.batch_size,
                extra_save_updates=extra, stop_at_update=warm_updates,
                eval_bundles={"audit_split_dev": eval_bundles["audit_split_dev"]}, eval_every_epochs=2,
            )
            torch.cuda.empty_cache()

        warm_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
        init_state = warm_ckpt["model"]
        init_hash = base_train.file_digest(warm_path)
        del warm_ckpt

        # Step 2: 5-fold cross-fitted teachers on s1337 b10 from ep-8 warm-start
        args.budget = 0.10
        b_root = s_root / "b10"
        docs, props = base_train.training_pool(args, "soft_atgl_paired")
        c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=args.max_seq_length)
        t_cache = b_root / "audit_teachers"
        imputer_cache = train_fold_teachers_batched(
            args, docs, props, c_data, rel2id, init_state, init_hash,
            cache_dir=t_cache, teacher_updates=args.teacher_updates, batch_size=args.batch_size,
        )

        # Step 3: Dev-only alpha selection on audit_split_dev (ZERO dev_clean_499 / test_sealed!)
        dev_only = {"audit_split_dev": eval_bundles["audit_split_dev"]}
        for alpha in args.alphas:
            a_tag = f"{alpha:g}"
            out_d = b_root / f"paired_soft_atgl_a{a_tag}"
            exp_cfg = build_expected_config(
                args, "soft_atgl_paired", docs, props, rel2id,
                total_updates=ft_updates, batch_size=args.batch_size,
                init_hash=init_hash, imputer_manifest_path=t_cache / "manifest.json",
                atgl_alpha=alpha, lambda_g=1.0,
            )
            if not verify_completed_run(out_d, exp_cfg, allow_legacy_provenance=args.allow_legacy_provenance):
                print(f"\n=== [s{seed} b10 DEV-ONLY] Training paired_soft_atgl_a{a_tag} ({ft_updates} upd, {args.finetune_epochs}ep) ===", flush=True)
                train_single_run(
                    args, "soft_atgl_paired", docs, props, c_data, rel2id,
                    output_dir=out_d, total_updates=ft_updates, batch_size=args.batch_size,
                    init_state=init_state, init_hash=init_hash,
                    imputer_cache=imputer_cache, imputer_manifest_path=t_cache / "manifest.json",
                    atgl_alpha=alpha,
                    lambda_g=1.0, eval_bundles=dev_only, eval_every_epochs=1,
                )
                torch.cuda.empty_cache()

        print("\n=== [DEV-ONLY ALPHA SELECTION SUMMARY on audit_split_dev (29 docs)] ===", flush=True)
        for alpha in args.alphas:
            a_tag = f"{alpha:g}"
            m = base_train.read_json(b_root / f"paired_soft_atgl_a{a_tag}" / "metrics.json").get("audit_split_dev", {})
            print(f"  alpha={a_tag:>4s}: audit_split_dev F1={m.get('f1')} P={m.get('precision')} R={m.get('recall')} LT50={m.get('long_tail_bottom50_f1')} RevR={m.get('revised_only_recall')}", flush=True)
        return

    if args.mode == "bench1ep":
        args.seed = args.audit_seed = 1337
        args.budget = 1.0
        docs, props = base_train.training_pool(args, "atlop_oracle")
        c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=args.max_seq_length)
        print(f"Pre-tokenized {len(c_data)} train docs.", flush=True)
        train_single_run(
            args, "atlop_oracle", docs, props, c_data, rel2id,
            output_dir=args.out_root / "_bench1ep",
            total_updates=math.ceil(len(docs) / args.batch_size),
            batch_size=args.batch_size,
            eval_bundles={"dev_clean_499": eval_bundles["dev_clean_499"]},
            eval_every_epochs=1,
        )
        return

    for seed in args.seeds:
        args.seed = seed
        args.audit_seed = seed
        s_root = args.out_root / f"s{seed}"
        updates_per_epoch = math.ceil(2895 / args.batch_size)  # 724
        full_updates = args.epochs * updates_per_epoch          # 21,720
        warm_updates = args.warm_epochs * updates_per_epoch     # 17,376
        ft_updates = args.finetune_epochs * updates_per_epoch   # 4,344

        # 1. Full 100% Oracle ATLoss (30 epochs)
        args.budget = 1.0
        oracle_docs, oracle_props = base_train.training_pool(args, "atlop_oracle")
        oracle_cached = CachedDocREDataset(oracle_docs, tokenizer, rel2id, label_mode="paired", max_seq_length=args.max_seq_length)
        exp_oracle_atloss = build_expected_config(
            args, "atlop_oracle", oracle_docs, oracle_props, rel2id,
            total_updates=full_updates, batch_size=args.batch_size, atgl_alpha=16.5,
        )
        if not verify_completed_run(s_root / "atlop_oracle", exp_oracle_atloss, allow_legacy_provenance=args.allow_legacy_provenance):
            print(f"\n=== [s{seed}] Training 100% Full ATLoss ({full_updates} upd, {args.epochs}ep, bs={args.batch_size}) ===", flush=True)
            train_single_run(
                args, "atlop_oracle", oracle_docs, oracle_props, oracle_cached, rel2id,
                output_dir=s_root / "atlop_oracle", total_updates=full_updates, batch_size=args.batch_size,
                eval_bundles=eval_bundles, eval_every_epochs=5,
            )
            torch.cuda.empty_cache()

        if args.mode == "oracle_check":
            continue

        # 2. Full 100% Oracle ATGL (alpha=16.5, 30 epochs)
        exp_oracle_atgl = build_expected_config(
            args, "atlop_oracle_atgl", oracle_docs, oracle_props, rel2id,
            total_updates=full_updates, batch_size=args.batch_size, atgl_alpha=16.5,
        )
        if not verify_completed_run(s_root / "atlop_oracle_atgl", exp_oracle_atgl, allow_legacy_provenance=args.allow_legacy_provenance):
            print(f"\n=== [s{seed}] Training 100% Full ATGL a=16.5 ({full_updates} upd, {args.epochs}ep) ===", flush=True)
            train_single_run(
                args, "atlop_oracle_atgl", oracle_docs, oracle_props, oracle_cached, rel2id,
                output_dir=s_root / "atlop_oracle_atgl", total_updates=full_updates, batch_size=args.batch_size,
                atgl_alpha=16.5, eval_bundles=eval_bundles, eval_every_epochs=10,
            )
            torch.cuda.empty_cache()

        # 3. 0% Original ATLOP (30 epochs, saving warm_start checkpoint at args.warm_epochs)
        args.budget = 0.0
        orig_docs, orig_props = base_train.training_pool(args, "atlop_orig")
        orig_cached = CachedDocREDataset(orig_docs, tokenizer, rel2id, label_mode="orig", max_seq_length=args.max_seq_length)
        warm_name = f"warm_start_ep{args.warm_epochs}.pt"
        warm_path = s_root / "atlop_orig" / warm_name
        exp_orig = build_expected_config(
            args, "atlop_orig", orig_docs, orig_props, rel2id,
            total_updates=full_updates, batch_size=args.batch_size, atgl_alpha=16.5,
        )
        if not verify_completed_run(s_root / "atlop_orig", exp_orig, allow_legacy_provenance=args.allow_legacy_provenance):
            print(f"\n=== [s{seed}] Training 0% ATLOP orig ({full_updates} upd, {warm_name}@{warm_updates}) ===", flush=True)
            extra = {6 * updates_per_epoch: "warm_start_ep6.pt", warm_updates: warm_name}
            train_single_run(
                args, "atlop_orig", orig_docs, orig_props, orig_cached, rel2id,
                output_dir=s_root / "atlop_orig", total_updates=full_updates, batch_size=args.batch_size,
                extra_save_updates=extra, eval_bundles=eval_bundles, eval_every_epochs=10,
            )
            torch.cuda.empty_cache()
        elif not warm_path.is_file():
            print(f"\n=== [s{seed}] Extracting {warm_name} ({warm_updates}/{full_updates} upd) ===", flush=True)
            extra = {6 * updates_per_epoch: "warm_start_ep6.pt", warm_updates: warm_name}
            train_single_run(
                args, "atlop_orig", orig_docs, orig_props, orig_cached, rel2id,
                output_dir=s_root / "atlop_orig", total_updates=full_updates, batch_size=args.batch_size,
                extra_save_updates=extra, stop_at_update=warm_updates,
                eval_bundles={"audit_split_dev": eval_bundles["audit_split_dev"]}, eval_every_epochs=2,
            )
            torch.cuda.empty_cache()

        warm_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
        init_state = warm_ckpt["model"]
        init_hash = base_train.file_digest(warm_path)
        del warm_ckpt

        # 4. Per-budget core suite: 10% and 5%
        a_tag = f"{args.paired_alpha:g}"
        for budget in args.budgets:
            args.budget = budget
            b_tag = f"b{int(round(budget * 100))}"
            b_root = s_root / b_tag
            docs, props = base_train.training_pool(args, "soft_atgl_paired")
            c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=args.max_seq_length)

            # 4a. Audit-only baselines (same ft_updates as paired methods!)
            for name, var, alpha in [
                ("finetune_atloss", "finetune", 16.5),
                ("hard_atgl_a16.5", "finetune_atgl", 16.5),
            ]:
                out_d = b_root / name
                exp_cfg = build_expected_config(
                    args, var, docs, props, rel2id,
                    total_updates=ft_updates, batch_size=args.batch_size,
                    init_hash=init_hash, atgl_alpha=alpha,
                )
                if not verify_completed_run(out_d, exp_cfg, allow_legacy_provenance=args.allow_legacy_provenance):
                    print(f"\n=== [s{seed} {b_tag}] Training {name} ({ft_updates} upd, {args.finetune_epochs}ep) ===", flush=True)
                    train_single_run(
                        args, var, docs, props, c_data, rel2id,
                        output_dir=out_d, total_updates=ft_updates, batch_size=args.batch_size,
                        init_state=init_state, init_hash=init_hash, atgl_alpha=alpha,
                        eval_bundles=eval_bundles, eval_every_epochs=2,
                    )
                    torch.cuda.empty_cache()

            # 4b. 5 Fold-External Teachers
            t_cache = b_root / "audit_teachers"
            imputer_cache = train_fold_teachers_batched(
                args, docs, props, c_data, rel2id, init_state, init_hash,
                cache_dir=t_cache, teacher_updates=args.teacher_updates, batch_size=args.batch_size,
            )
            t_manifest_path = t_cache / "manifest.json"

            # 4c. Locked Paired Soft-ATGL (alpha selected on audit_split_dev) and Paired Soft-BCE (w+=1.0)
            for name, var, alpha, bce_w in [
                (f"paired_soft_atgl_a{a_tag}", "soft_atgl_paired", args.paired_alpha, 1.0),
                ("paired_soft_bce_w1", "soft_bce_paired", args.paired_alpha, 1.0),
            ]:
                out_d = b_root / name
                exp_cfg = build_expected_config(
                    args, var, docs, props, rel2id,
                    total_updates=ft_updates, batch_size=args.batch_size,
                    init_hash=init_hash, imputer_manifest_path=t_manifest_path,
                    atgl_alpha=alpha, bce_pos_weight=bce_w, lambda_g=1.0,
                )
                if not verify_completed_run(out_d, exp_cfg, allow_legacy_provenance=args.allow_legacy_provenance):
                    print(f"\n=== [s{seed} {b_tag}] Training {name} ({ft_updates} upd, {args.finetune_epochs}ep) ===", flush=True)
                    train_single_run(
                        args, var, docs, props, c_data, rel2id,
                        output_dir=out_d, total_updates=ft_updates, batch_size=args.batch_size,
                        init_state=init_state, init_hash=init_hash,
                        imputer_cache=imputer_cache, imputer_manifest_path=t_manifest_path,
                        atgl_alpha=alpha, bce_pos_weight=bce_w,
                        lambda_g=1.0, eval_bundles=eval_bundles, eval_every_epochs=1,
                    )
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
