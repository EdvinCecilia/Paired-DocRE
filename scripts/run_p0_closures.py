#!/usr/bin/env python3
"""P0 Audit Closure Runner (GPU 0 only, explicit cased tokenizer + strict provenance).

Executes three targeted closure jobs cleanly isolated from legacy runs:
  1. dwie_cased: Re-run DWIE (Uniform + Structured, rho=0.5, s1337, val_fold=0)
     with explicit do_lower_case=False (fixing P0.1 silent lowercasing), full
     alpha grid {2.0, 3.0, 16.5} for both Hard-ATGL and Paired Soft-ATGL, and
     verified sealed test evaluation + 10,000-draw paired bootstrap.
  2. hard_atgl_controls: Re-run Hard-ATGL (alpha=16.5 and symmetric alpha=12.0)
     on Re-DocRED BERT-base (30ep cased ep24 warm-start) across {s1337, s2027} x
     {b10, b5}, saving checkpoints at epochs {1, 2, 3, 4, 5, 6} along the exact
     4,344-step schedule, selecting strictly on 29-doc audit_split_dev (earliest
     epoch tie-break), and evaluating paid-dev-selected, ep2, and ep6 (closing P0.2).
  3. table7_bert_alphas: Complete 2-seed 30-epoch cased BERT-base alpha grid
     {8.0, 12.0, 16.5} on b10 (evaluating existing s1337 a16.5 and running s2027
     a8.0 and a16.5 with strict verified teacher cache checks) (closing P0.5).
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from itertools import islice
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.run_bert_30ep import (
    CachedDocREDataset,
    batched_forward,
    build_optimizer,
    compute_doc_loss,
    evaluate_cached,
    evaluate_saved_run,
    load_imputer_cache,
    split_by_doc,
)
from scripts import eval_external_sealed_test as ext_eval
from scripts import run_external as ext_run
from src import train as base_train
from src.data import collate_docre, load_rel2id
from src.losses import decode_atlop
from src.metrics import evaluate_comprehensive
from src.model import ATLOPModel

BERT_CASED_PATH = Path(os.environ.get("BERT_CASED_PATH", "bert-base-cased"))


def load_verified_cased_tokenizer(model_path: Path):
    is_local = Path(model_path).exists()
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=is_local, do_lower_case=False)
    sample = tok.tokenize("Barack Obama")
    if sample != ["Barack", "Obama"] or getattr(tok, "do_lower_case", None) is not False:
        raise RuntimeError(f"Cased tokenizer verification failed: sample={sample}, do_lower_case={getattr(tok, 'do_lower_case', None)}")
    vocab_file = Path(model_path) / "vocab.txt"
    vocab_hash = base_train.file_digest(vocab_file) if vocab_file.is_file() else f"hub:{model_path}"
    return tok, vocab_hash


def verify_teacher_cache(cache_dir: Path, docs, *, expected_init_hash: str, expected_teacher_updates: int, expected_budget: float, expected_seed: int):
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing teacher manifest: {manifest_path}")
    man = base_train.read_json(manifest_path)
    if man.get("init_checkpoint_sha256") != expected_init_hash:
        raise ValueError(f"Teacher cache init_hash mismatch: {man.get('init_checkpoint_sha256')} != {expected_init_hash}")
    if man.get("teacher_updates") != expected_teacher_updates:
        raise ValueError(f"Teacher cache updates mismatch: {man.get('teacher_updates')} != {expected_teacher_updates}")
    if not math.isclose(float(man.get("budget", -1)), expected_budget, abs_tol=1e-9):
        raise ValueError(f"Teacher cache budget mismatch: {man.get('budget')} != {expected_budget}")
    if man.get("seed") != expected_seed:
        raise ValueError(f"Teacher cache seed mismatch: {man.get('seed')} != {expected_seed}")
    missing = [d["doc_id"] for d in docs if not (cache_dir / "docs" / f"{d['doc_id']}.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} teacher .npz docs in {cache_dir}")
    return base_train.file_digest(manifest_path)


# =============================================================================
# JOB 1: DWIE Cased Batched Rerun (P0.1 Closure)
# =============================================================================

@torch.no_grad()
def evaluate_dwie_cached(model, gold_docs, aligned_docs, cached_ds, rel2id, train_rel_freqs, device, batch_size=8):
    model.eval()
    id_to_rel = {idx: pid for pid, idx in rel2id.items()}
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
        predictions, gold_docs, aligned_docs, (), (),
        probs=probabilities, rel2id=rel2id, train_relation_freqs=train_rel_freqs,
    )
    return predictions, metrics


def train_dwie_single(
    *, variant, docs, props, cached_data, rel2id, output_dir: Path,
    total_updates: int, effective_batch: int = 8, micro_batch: int = 4,
    seed: int = 1337, init_state=None, init_hash=None, save_update: int = None,
    imputer_cache: dict = None, imputer_manifest_hash: str = None,
    atgl_alpha: float = 16.5, lambda_g: float = 1.0,
    val_bundle=None, train_rel_freqs=None, vocab_hash: str = "",
):
    base_train.seed_everything(seed)
    device = torch.device("cuda")
    bf16_active = torch.cuda.is_bf16_supported()
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)

    model = ATLOPModel(str(BERT_CASED_PATH), num_labels=len(rel2id), grad_checkpointing=False).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit = [i for i, d in enumerate(docs) if d["doc_id"] in props]
    audit_set = set(audit)
    is_paired = variant == "soft_atgl_paired"
    is_finetune = variant in {"finetune", "finetune_atgl"}
    indices = audit if is_finetune else list(range(len(docs)))

    pairs = [len(d["vertexSet"]) * (len(d["vertexSet"]) - 1) for d in docs]
    mean_pairs = sum(pairs) / len(pairs)
    audit_rate = len(audit) / len(docs)

    optimizer, scheduler, warmup = build_optimizer(
        model, total_updates, encoder_lr=5e-5, head_lr=1e-4, weight_decay=0.01, warmup_ratio=0.06,
    )

    n_micro = effective_batch // micro_batch
    if effective_batch % micro_batch != 0:
        raise ValueError("effective_batch must be divisible by micro_batch")

    config = {
        "corpus": "dwie",
        "variant": variant,
        "seed": seed,
        "model_name_or_path": str(BERT_CASED_PATH),
        "tokenizer_do_lower_case": False,
        "vocab_sha256": vocab_hash,
        "bf16_active": bf16_active,
        "max_seq_length": 1024,
        "max_pred_per_pair": 4,
        "micro_batch_size": micro_batch,
        "grad_accum_steps": n_micro,
        "effective_batch_size": effective_batch,
        "max_updates": total_updates,
        "warmup_updates": warmup,
        "encoder_lr": 5e-5,
        "head_lr": 1e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "atgl_alpha": atgl_alpha,
        "lambda_g": lambda_g,
        "bounded_margin": False,
        "train_docs": len(docs),
        "audited_train_docs": len(audit),
        "audited_ids": [docs[i]["doc_id"] for i in audit],
        "pi_audit": props,
        "init_checkpoint_sha256": init_hash,
        "imputer_manifest_sha256": imputer_manifest_hash,
        "original_pool_sha256": base_train.digest(base_train.original_pool(docs)),
        "rel2id": rel2id,
    }
    (output_dir / "metrics.json").unlink(missing_ok=True)
    base_train.save_json(output_dir / "config.json", config)

    def save_ckpt(name, upd):
        base_train.atomic_write(
            output_dir / name,
            lambda s: torch.save({"model": model.state_dict(), "config": config, "update": upd}, s),
            binary=True,
        )

    rng = random.Random(seed)
    audit_rng = random.Random(f"audit:{seed}")
    if is_paired:
        unaudited_stream = base_train.shuffled_passes((i for i in range(len(docs)) if i not in audit_set), rng)
        audit_samples = [(i, props[docs[i]["doc_id"]]) for i in audit]

    model.train()
    losses = []
    for update in range(1, total_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        if is_paired:
            u_all = list(islice(unaudited_stream, effective_batch))
            a_all = [audit_rng.choice(audit_samples) for _ in range(effective_batch)]
            scale_u = lambda_g * (1.0 - audit_rate) / max(1, len(u_all))
            scale_a = audit_rate / len(a_all)
            for s in range(0, len(u_all), micro_batch):
                u_chunk = u_all[s:s + micro_batch]
                if not any(pairs[i] for i in u_chunk):
                    continue
                u_batch = collate_docre([cached_data[i] for i in u_chunk])
                u_logits, u_counts = batched_forward(model, u_batch, device, bf16=True)
                u_loss = torch.zeros((), device=device)
                for idx_i, d_logits in zip(u_chunk, split_by_doc(u_logits, u_counts)):
                    if pairs[idx_i]:
                        w = pairs[idx_i] / mean_pairs
                        m_d = imputer_cache[docs[idx_i]["doc_id"]].to(device, non_blocking=True)
                        u_loss = u_loss + (scale_u * w) * compute_doc_loss(
                            variant, d_logits, m_d, atgl_alpha=atgl_alpha, is_soft=True,
                        )
                if u_loss.requires_grad:
                    u_loss.backward()
                step_loss += u_loss.detach().item()
            for s in range(0, len(a_all), micro_batch):
                a_chunk = a_all[s:s + micro_batch]
                a_idxs = [i for i, _ in a_chunk]
                if not any(pairs[i] for i in a_idxs):
                    continue
                a_batch = collate_docre([cached_data[i] for i in a_idxs])
                a_logits, a_counts = batched_forward(model, a_batch, device, bf16=True)
                a_loss = torch.zeros((), device=device)
                for (idx_i, pi_i), d_logits in zip(a_chunk, split_by_doc(a_logits, a_counts)):
                    if pairs[idx_i]:
                        w = pairs[idx_i] / mean_pairs
                        rev = cached_data[idx_i]["rev_labels"][:, 1:].to(device, non_blocking=True)
                        a_loss = a_loss + (scale_a * w / pi_i) * compute_doc_loss(
                            variant, d_logits, rev, atgl_alpha=atgl_alpha, is_soft=False,
                        )
                if a_loss.requires_grad:
                    a_loss.backward()
                step_loss += a_loss.detach().item()
        else:
            b_all = [rng.choice(indices) for _ in range(effective_batch)]
            label_key = "orig_labels" if variant == "atlop_orig" else "rev_labels"
            for s in range(0, len(b_all), micro_batch):
                b_chunk = b_all[s:s + micro_batch]
                if not any(pairs[i] for i in b_chunk):
                    continue
                batch = collate_docre([cached_data[i] for i in b_chunk])
                logits, counts = batched_forward(model, batch, device, bf16=True)
                loss_c = torch.zeros((), device=device)
                for idx_i, d_logits in zip(b_chunk, split_by_doc(logits, counts)):
                    if pairs[idx_i]:
                        lbl = cached_data[idx_i][label_key].to(device, non_blocking=True)
                        loss_c = loss_c + compute_doc_loss(
                            variant, d_logits, lbl, atgl_alpha=atgl_alpha,
                        ) / effective_batch
                if loss_c.requires_grad:
                    loss_c.backward()
                step_loss += loss_c.detach().item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append(step_loss)
        if save_update is not None and update == save_update:
            save_ckpt("warm_start.pt", update)

    save_ckpt("best.pt", total_updates)
    summary = {
        "variant": variant,
        "updates": total_updates,
        "final_loss": float(np.mean(losses[-20:])),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
        "checkpoint_sha256": base_train.file_digest(output_dir / "best.pt"),
    }
    if val_bundle is not None:
        g_val, a_val, c_val = val_bundle
        preds, em = evaluate_dwie_cached(model, g_val, a_val, c_val, rel2id, train_rel_freqs, device, batch_size=2)
        em["eval_split"] = "dwie_val_fold_0"
        em["checkpoint_sha256"] = summary["checkpoint_sha256"]
        em["gold_sha256"] = base_train.digest(g_val)
        base_train.save_json(output_dir / "dev_predictions.json", preds)
        summary.update(em)
        print(
            f"  [DWIE {output_dir.parent.name}/{output_dir.name}] "
            f"val_fold0 F1={100*em['f1']:.2f} P={100*em['precision']:.2f} R={100*em['recall']:.2f} "
            f"({summary['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    base_train.save_json(output_dir / "metrics.json", summary)
    return model, summary


def run_dwie_cased(tokenizer, vocab_hash: str):
    print("\n" + "=" * 72, flush=True)
    print("JOB 1: DWIE Cased Batched Rerun (P0.1 Closure, do_lower_case=False)", flush=True)
    print("=" * 72, flush=True)
    out_root = REPO_ROOT / "runs" / "dwie_cased"
    processed = REPO_ROOT / "data" / "processed" / "external" / "dwie"
    rel2id = load_rel2id(processed / "rel2id.json")
    ext_eval.verify_inputs("dwie", processed)
    test_gold, test_stats = ext_eval.load_dwie_gold(rel2id, processed)
    test_cached = CachedDocREDataset(test_gold, tokenizer, rel2id, label_mode="rev", max_seq_length=1024)
    device = torch.device("cuda")

    all_sealed = {}
    for mech in ("random", "structured"):
        m_root = out_root / f"dwie_{mech}_rho0.5_s1337"
        args_ns = argparse.Namespace(
            corpus="dwie", mechanism=mech, rho=0.5, mask_seed=1337, audit_seed=1337,
            budget=0.10, val_fold=0, data_root=REPO_ROOT / "data" / "processed" / "external",
            defer_eval=False,
        )
        (g_val, a_val), _ = ext_run.external_validation_data(args_ns)
        val_cached = CachedDocREDataset(g_val, tokenizer, rel2id, label_mode="rev", max_seq_length=1024)
        val_bundle = (g_val, a_val, val_cached)

        # Shared oracle runs (only once, copy/reuse for structured)
        oracle_docs, oracle_props = ext_run.external_training_pool(args_ns, "atlop_oracle")
        oracle_cached = CachedDocREDataset(oracle_docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024)
        rel_freqs = ext_run.visible_relation_freqs(oracle_docs)
        for oname, ovar in (("atlop_oracle", "atlop_oracle"), ("atlop_oracle_atgl", "atlop_oracle_atgl")):
            od = m_root / oname
            shared_od = out_root / "dwie_random_rho0.5_s1337" / oname
            if not (od / "metrics.json").is_file():
                if mech == "structured" and (shared_od / "metrics.json").is_file():
                    shutil.copytree(shared_od, od, dirs_exist_ok=True)
                else:
                    train_dwie_single(
                        variant=ovar, docs=oracle_docs, props=oracle_props, cached_data=oracle_cached,
                        rel2id=rel2id, output_dir=od, total_updates=710, atgl_alpha=16.5,
                        val_bundle=val_bundle, train_rel_freqs=rel_freqs, vocab_hash=vocab_hash,
                    )
                    torch.cuda.empty_cache()

        # 0% orig + warm_start@560
        orig_docs, orig_props = ext_run.external_training_pool(args_ns, "atlop_orig")
        orig_cached = CachedDocREDataset(orig_docs, tokenizer, rel2id, label_mode="orig", max_seq_length=1024)
        orig_dir = m_root / "atlop_orig"
        if not (orig_dir / "warm_start.pt").is_file() or not (orig_dir / "metrics.json").is_file():
            train_dwie_single(
                variant="atlop_orig", docs=orig_docs, props=orig_props, cached_data=orig_cached,
                rel2id=rel2id, output_dir=orig_dir, total_updates=710, save_update=560,
                val_bundle=val_bundle, train_rel_freqs=rel_freqs, vocab_hash=vocab_hash,
            )
            torch.cuda.empty_cache()

        warm_path = orig_dir / "warm_start.pt"
        w_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
        init_state = w_ckpt["model"]
        init_hash = base_train.file_digest(warm_path)
        del w_ckpt

        # Paired pool & 4-fold cross-fitted teachers (folds 1..4 since val_fold=0)
        docs, props = ext_run.external_training_pool(args_ns, "soft_atgl_paired")
        c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024)
        t_cache = m_root / "audit_imputer"
        t_man = t_cache / "manifest.json"
        if not t_man.is_file():
            folds = sorted({d["fold"] for d in docs})
            fold_rates = {}
            t_t0 = time.monotonic()
            for fold in folds:
                target_idxs = [i for i, d in enumerate(docs) if d["fold"] == fold]
                source_docs = [d for d in docs if d["doc_id"] in props and d["fold"] != fold]
                source_props = {d["doc_id"]: props[d["doc_id"]] for d in source_docs}
                src_ids = {d["doc_id"] for d in source_docs}
                src_cached = CachedDocREDataset.__new__(CachedDocREDataset)
                src_cached.docs = source_docs
                src_cached.samples = [c_data[i] for i, d in enumerate(docs) if d["doc_id"] in src_ids]

                del_s1 = tot_s1 = 0
                for s in src_cached.samples:
                    obs = s["orig_labels"][:, 1:].bool()
                    rev = s["rev_labels"][:, 1:].bool()
                    tot_s1 += int(obs.sum())
                    del_s1 += int((obs & ~rev).sum())
                b_del = (del_s1 + 0.5) / (tot_s1 + 1.0)
                fold_rates[str(fold)] = b_del

                model, _ = train_dwie_single(
                    variant="finetune", docs=source_docs, props=source_props, cached_data=src_cached,
                    rel2id=rel2id, output_dir=t_cache / "folds" / f"fold_{fold}",
                    total_updates=280, init_state=init_state, init_hash=init_hash, vocab_hash=vocab_hash,
                )
                model.eval()
                with torch.inference_mode():
                    for start in range(0, len(target_idxs), 8):
                        chunk = target_idxs[start:start + 8]
                        batch = collate_docre([c_data[i] for i in chunk])
                        logits, counts = batched_forward(model, batch, device, bf16=False)
                        for idx_i, d_logits in zip(chunk, split_by_doc(logits, counts)):
                            margin = d_logits[:, 1:] - d_logits[:, :1]
                            m_d = margin.sigmoid().cpu()
                            m_d.masked_fill_(c_data[idx_i]["orig_labels"][:, 1:].bool(), 1.0 - b_del)
                            base_train.save_npz(t_cache / "docs" / f"{docs[idx_i]['doc_id']}.npz", m_d=m_d.numpy())
                del model
                torch.cuda.empty_cache()
            audited_samples = [c_data[i] for i, d in enumerate(docs) if d["doc_id"] in props]
            diag = base_train.audit_teacher_diagnostics(t_cache, audited_samples)
            base_train.save_json(t_cache / "diagnostics.json", {**diag, "b_del_by_fold": fold_rates, "elapsed_seconds": round(time.monotonic() - t_t0, 1)})
            base_train.save_json(t_man, {
                "corpus": "dwie", "mechanism": mech, "budget": 0.10, "seed": 1337,
                "teacher_updates": 280, "init_checkpoint_sha256": init_hash,
                "tokenizer_do_lower_case": False, "vocab_sha256": vocab_hash,
            })
            print(f"  [DWIE {mech} Teachers DONE in {time.monotonic()-t_t0:.1f}s] s0_auprc={100*(diag['s0_auprc'] or 0):.2f}", flush=True)

        imputer_hash = base_train.file_digest(t_man)
        imputer_cache = load_imputer_cache(t_cache, docs)

        # Students: finetune + full alpha grid {2.0, 3.0, 16.5} for BOTH Hard-ATGL and Paired Soft-ATGL
        student_specs = [
            ("finetune", "finetune", 16.5, False),
            ("finetune_atgl_a2.0", "finetune_atgl", 2.0, False),
            ("finetune_atgl_a3.0", "finetune_atgl", 3.0, False),
            ("finetune_atgl_a16.5", "finetune_atgl", 16.5, False),
            ("soft_atgl_paired_a2.0", "soft_atgl_paired", 2.0, True),
            ("soft_atgl_paired_a3.0", "soft_atgl_paired", 3.0, True),
            ("soft_atgl_paired_a16.5", "soft_atgl_paired", 16.5, True),
        ]
        for sname, svar, salpha, uses_imp in student_specs:
            sd = m_root / sname
            if not (sd / "metrics.json").is_file():
                train_dwie_single(
                    variant=svar, docs=docs, props=props, cached_data=c_data, rel2id=rel2id,
                    output_dir=sd, total_updates=280, init_state=init_state, init_hash=init_hash,
                    imputer_cache=imputer_cache if uses_imp else None,
                    imputer_manifest_hash=imputer_hash if uses_imp else None,
                    atgl_alpha=salpha, lambda_g=1.0, val_bundle=val_bundle,
                    train_rel_freqs=rel_freqs, vocab_hash=vocab_hash,
                )
                torch.cuda.empty_cache()

        # Select winning paired alpha strictly by dwie_val_fold_0 F1
        paired_devs = {
            a: base_train.read_json(m_root / f"soft_atgl_paired_a{a:.1f}" / "metrics.json")["f1"]
            for a in (2.0, 3.0, 16.5)
        }
        best_alpha = max((2.0, 3.0, 16.5), key=lambda a: paired_devs[a])
        print(f"  [DWIE {mech}] val_fold0 paired F1s: { {k: round(100*v,2) for k,v in paired_devs.items()} } -> SELECTED alpha={best_alpha}", flush=True)

        # Sealed test evaluation for all DWIE models
        all_names = ["atlop_orig", "finetune", "finetune_atgl_a2.0", "finetune_atgl_a3.0", "finetune_atgl_a16.5",
                     "soft_atgl_paired_a2.0", "soft_atgl_paired_a3.0", "soft_atgl_paired_a16.5",
                     "atlop_oracle", "atlop_oracle_atgl"]
        preds_by_name = {}
        mech_results = {"selected_alpha": best_alpha, "paired_val_f1s": paired_devs, "methods": {}}
        sealed_dir = out_root / "sealed_test" / mech
        for name in all_names:
            ckpt_p = m_root / name / "best.pt"
            out_m = sealed_dir / name / "metrics.json"
            out_p = sealed_dir / name / "test_predictions.json"
            if out_m.is_file() and out_p.is_file():
                preds = base_train.read_json(out_p)
                em = base_train.read_json(out_m)
            else:
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                mod = ATLOPModel(str(BERT_CASED_PATH), num_labels=len(rel2id), grad_checkpointing=False).to(device)
                mod.load_state_dict(ck["model"])
                preds, em = evaluate_dwie_cached(mod, test_gold, None, test_cached, rel2id, rel_freqs, device)
                em["checkpoint_sha256"] = base_train.file_digest(ckpt_p)
                em["gold_sha256"] = base_train.digest(test_gold)
                em["tokenizer_do_lower_case"] = False
                base_train.save_json(out_p, preds)
                base_train.save_json(out_m, em)
                del mod, ck
                torch.cuda.empty_cache()
            preds_by_name[name] = preds
            mech_results["methods"][name] = {
                "dev_f1": round(100 * base_train.read_json(m_root / name / "metrics.json")["f1"], 2),
                "test_f1": round(100 * em["f1"], 2),
                "test_p": round(100 * em["precision"], 2),
                "test_r": round(100 * em["recall"], 2),
                "test_lt50": round(100 * em["long_tail_bottom50_f1"], 2),
                "num_preds": len(preds),
            }
            print(f"    >>> DWIE {mech:10s} {name:24s} | dev={mech_results['methods'][name]['dev_f1']:5.2f} | test F1={mech_results['methods'][name]['test_f1']:5.2f} P={mech_results['methods'][name]['test_p']:5.2f} R={mech_results['methods'][name]['test_r']:5.2f}", flush=True)

        anchor = f"soft_atgl_paired_a{best_alpha:.1f}"
        boot = ext_eval.compute_bootstrap_matrix(
            all_names, preds_by_name, test_gold, primary_label=anchor, n_resamples=10_000, seed=0,
        )
        mech_results["bootstrap_vs_selected"] = boot
        all_sealed[mech] = mech_results
        for b in boot:
            if b["b"] in {"finetune", f"finetune_atgl_a{best_alpha:.1f}", "finetune_atgl_a16.5"}:
                print(f"    [BOOT {mech}] {b['a']} - {b['b']}: {100*b['delta_f1']:+.2f} [{100*b['ci_low']:+.2f}, {100*b['ci_high']:+.2f}] ({b['verdict']})", flush=True)

    base_train.save_json(out_root / "sealed_test" / "summary.json", {"test_stats": test_stats, "results": all_sealed})


# =============================================================================
# JOB 2: Hard-ATGL Early-Checkpoint Trajectory + Symmetric alpha=12 (P0.2 Closure)
# =============================================================================

def run_hard_atgl_trajectory(
    args, docs, props, cached_data, rel2id, *,
    output_dir: Path, init_state, init_hash: str, alpha: float,
    eval_bundles: dict, vocab_hash: str,
):
    """Run exact 4,344-step Hard-ATGL saving ep 1..6 checkpoints, select strictly on audit_split_dev."""
    if (output_dir / "trajectory_summary.json").is_file():
        print(f"  [Skip completed trajectory] {output_dir}", flush=True)
        return base_train.read_json(output_dir / "trajectory_summary.json")

    base_train.seed_everything(args.seed)
    device = torch.device("cuda")
    bf16_active = torch.cuda.is_bf16_supported()
    t0 = time.monotonic()
    model = ATLOPModel(str(BERT_CASED_PATH), num_labels=len(rel2id), grad_checkpointing=False).to(device)
    model.load_state_dict(init_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit = [i for i, d in enumerate(docs) if d["doc_id"] in props]
    total_updates = 4344
    updates_per_epoch = 724
    batch_size = 4
    optimizer, scheduler, warmup = build_optimizer(
        model, total_updates, encoder_lr=5e-5, head_lr=1e-4, weight_decay=0.01, warmup_ratio=0.06,
    )
    config = {
        "variant": "finetune_atgl",
        "seed": args.seed,
        "audit_seed": args.audit_seed,
        "budget": args.budget,
        "atgl_alpha": alpha,
        "tokenizer_do_lower_case": False,
        "vocab_sha256": vocab_hash,
        "bf16_active": bf16_active,
        "micro_batch_size": batch_size,
        "grad_accum_steps": 1,
        "effective_batch_size": batch_size,
        "max_updates": total_updates,
        "warmup_updates": warmup,
        "init_checkpoint_sha256": init_hash,
        "audited_train_docs": len(audit),
        "audited_ids": [docs[i]["doc_id"] for i in audit],
        "rel2id": rel2id,
    }
    base_train.save_json(output_dir / "config.json", config)

    rng = random.Random(args.seed)
    doc_stream = base_train.shuffled_passes(audit, rng)
    pairs = [len(d["vertexSet"]) * (len(d["vertexSet"]) - 1) for d in docs]

    ep_records = []
    update = 0
    for ep in range(1, 7):
        model.train()
        ep_t0 = time.monotonic()
        ep_losses = []
        while update < ep * updates_per_epoch:
            optimizer.zero_grad(set_to_none=True)
            b_idxs = list(islice(doc_stream, batch_size))
            batch = collate_docre([cached_data[i] for i in b_idxs])
            logits, counts = batched_forward(model, batch, device, bf16=True)
            loss = torch.zeros((), device=device)
            for idx_i, d_logits in zip(b_idxs, split_by_doc(logits, counts)):
                if pairs[idx_i]:
                    lbl = cached_data[idx_i]["rev_labels"].to(device, non_blocking=True)
                    loss = loss + compute_doc_loss("finetune_atgl", d_logits, lbl, atgl_alpha=alpha) / batch_size
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            ep_losses.append(loss.detach().item())
            update += 1

        # Save ep checkpoint & score ONLY audit_split_dev during training
        ckpt_path = output_dir / f"ckpt_ep{ep}.pt"
        base_train.atomic_write(
            ckpt_path,
            lambda s: torch.save({"model": model.state_dict(), "config": config, "update": update, "epoch": ep}, s),
            binary=True,
        )
        g_dev, a_dev, c_dev = eval_bundles["audit_split_dev"]
        _, em_dev = evaluate_cached(model, g_dev, a_dev, c_dev, rel2id, args)
        rec = {
            "epoch": ep,
            "updates": update,
            "train_loss": float(np.mean(ep_losses)),
            "epoch_sec": round(time.monotonic() - ep_t0, 2),
            "audit_split_dev_f1": float(em_dev["f1"]),
            "audit_split_dev_p": float(em_dev["precision"]),
            "audit_split_dev_r": float(em_dev["recall"]),
            "checkpoint_sha256": base_train.file_digest(ckpt_path),
        }
        ep_records.append(rec)
        print(
            f"  [Hard-ATGL a={alpha:g} s{args.seed} b{int(round(args.budget*100))} ep {ep} upd {update}] "
            f"loss={rec['train_loss']:.4f} ({rec['epoch_sec']:.1f}s) paid_dev F1={100*rec['audit_split_dev_f1']:.2f}",
            flush=True,
        )

    # Select strictly by 29-doc audit_split_dev F1 (earliest epoch tie-break)
    best_ep = max(ep_records, key=lambda r: (round(r["audit_split_dev_f1"], 12), -r["epoch"]))["epoch"]
    eval_epochs = sorted({best_ep, 2, 6})
    eval_results = {}
    for ep in eval_epochs:
        ckpt_path = output_dir / f"ckpt_ep{ep}.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        ep_out = {}
        for split_name in ("audit_split_dev", "dev_clean_499", "test_sealed"):
            g_docs, a_docs, c_ds = eval_bundles[split_name]
            preds, em = evaluate_cached(model, g_docs, a_docs, c_ds, rel2id, args)
            em["eval_split"] = split_name
            em["epoch"] = ep
            em["checkpoint_sha256"] = base_train.file_digest(ckpt_path)
            em["gold_sha256"] = base_train.digest(g_docs)
            sub_dir = output_dir / f"ep{ep}" / split_name
            base_train.save_json(sub_dir / ("test_predictions.json" if split_name == "test_sealed" else "dev_predictions.json"), preds)
            base_train.save_json(sub_dir / "metrics.json", em)
            ep_out[split_name] = {k: round(100.0 * em[k], 2) for k in ("f1", "ign_f1_orig", "precision", "recall", "inter_f1", "long_tail_bottom50_f1", "revised_only_recall") if em.get(k) is not None}
        eval_results[f"ep{ep}"] = ep_out
        print(
            f"  >>> TRAJ-EVAL [Hard-ATGL a={alpha:g} s{args.seed} b{int(round(args.budget*100))} ep{ep}{'*BEST-DEV*' if ep==best_ep else ''}] "
            f"paid_dev={ep_out['audit_split_dev']['f1']:.2f} dev499={ep_out['dev_clean_499']['f1']:.2f} "
            f"test={ep_out['test_sealed']['f1']:.2f} (Ign={ep_out['test_sealed']['ign_f1_orig']:.2f} LT50={ep_out['test_sealed']['long_tail_bottom50_f1']:.2f} RevR={ep_out['test_sealed']['revised_only_recall']:.2f})",
            flush=True,
        )
        del ck

    # Clean up non-evaluated intermediate checkpoints to save disk (~440MB each)
    for ep in range(1, 7):
        if ep not in eval_epochs:
            (output_dir / f"ckpt_ep{ep}.pt").unlink(missing_ok=True)

    summary = {
        "alpha": alpha,
        "seed": args.seed,
        "budget": args.budget,
        "paid_dev_selected_epoch": best_ep,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "epochs": ep_records,
        "evaluated": eval_results,
    }
    base_train.save_json(output_dir / "trajectory_summary.json", summary)
    del model
    torch.cuda.empty_cache()
    return summary


def run_hard_atgl_controls(tokenizer, vocab_hash: str, eval_bundles: dict, rel2id):
    print("\n" + "=" * 72, flush=True)
    print("JOB 2: Hard-ATGL Early-Checkpoint & Symmetric alpha=12 Controls (P0.2)", flush=True)
    print("=" * 72, flush=True)
    root = REPO_ROOT / "runs" / "bert_30ep_cased"
    args = argparse.Namespace(
        device="cuda", data_dir=REPO_ROOT / "data/processed", raw_dir=REPO_ROOT / "data/raw",
        model_name_or_path=BERT_CASED_PATH, max_seq_length=1024,
        dev_track="audit_split_dev", eval_split="test_sealed",
    )
    for seed in (1337, 2027):
        args.seed = args.audit_seed = seed
        warm_path = root / f"s{seed}" / "atlop_orig" / "warm_start_ep24.pt"
        if not warm_path.is_file():
            warm_path = root / f"s{seed}" / "atlop_orig" / "warm_start.pt"
        w_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
        init_state = w_ckpt["model"]
        init_hash = base_train.file_digest(warm_path)
        del w_ckpt
        for budget in (0.10, 0.05):
            args.budget = budget
            b_tag = f"b{int(round(budget * 100))}"
            docs, props = base_train.training_pool(args, "finetune_atgl")
            c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024)
            for alpha in (16.5, 12.0):
                out_d = root / f"s{seed}" / b_tag / f"hard_atgl_a{alpha:g}_traj"
                run_hard_atgl_trajectory(
                    args, docs, props, c_data, rel2id,
                    output_dir=out_d, init_state=init_state, init_hash=init_hash,
                    alpha=alpha, eval_bundles=eval_bundles, vocab_hash=vocab_hash,
                )
        del init_state


# =============================================================================
# JOB 3: Complete 2-Seed 30ep Cased BERT-base Alpha Grid {8, 12, 16.5} (P0.5)
# =============================================================================

def run_table7_bert_alphas(tokenizer, vocab_hash: str, eval_bundles: dict, rel2id):
    print("\n" + "=" * 72, flush=True)
    print("JOB 3: Complete 2-Seed 30ep Cased BERT-base b10 Alpha Grid {8, 12, 16.5}", flush=True)
    print("=" * 72, flush=True)
    root = REPO_ROOT / "runs" / "bert_30ep_cased"
    args = argparse.Namespace(
        device="cuda", data_dir=REPO_ROOT / "data/processed", raw_dir=REPO_ROOT / "data/raw",
        model_name_or_path=BERT_CASED_PATH, max_seq_length=1024,
        dev_track="audit_split_dev", eval_split="test_sealed",
        encoder_lr=5e-5, head_lr=1e-4, warmup_ratio=0.06, weight_decay=0.01,
        grad_clip=1.0, bf16=True,
    )

    # 3a. Promote & evaluate already-trained s1337 b10 a16.5 from _dev_select_routes
    s1337_src = root / "s1337" / "_dev_select_routes" / "routeA1_ep24_a16.5"
    s1337_dst = root / "s1337" / "b10" / "paired_soft_atgl_a16.5"
    if not (s1337_dst / "test_sealed" / "metrics.json").is_file():
        if not (s1337_dst / "best.pt").is_file():
            shutil.copytree(s1337_src, s1337_dst, dirs_exist_ok=True)
        evaluate_saved_run(args, s1337_dst, rel2id, eval_bundles, "paired_soft_atgl_a16.5 s1337 b10")

    # 3b. Run s2027 b10 a8.0 and a16.5 using strictly verified s2027 b10 teacher cache
    from scripts.run_bert_30ep import train_single_run
    args.seed = args.audit_seed = 2027
    args.budget = 0.10
    s_root = root / "s2027"
    warm_path = s_root / "atlop_orig" / "warm_start_ep24.pt"
    w_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
    init_state = w_ckpt["model"]
    init_hash = base_train.file_digest(warm_path)
    del w_ckpt

    docs, props = base_train.training_pool(args, "soft_atgl_paired")
    c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024)
    t_cache = s_root / "b10" / "audit_teachers"
    t_man_hash = verify_teacher_cache(
        t_cache, docs, expected_init_hash=init_hash, expected_teacher_updates=1448,
        expected_budget=0.10, expected_seed=2027,
    )
    print(f"  [Verified s2027 b10 teacher cache] manifest_sha256={t_man_hash[:16]}...", flush=True)
    imputer_cache = load_imputer_cache(t_cache, docs)

    for alpha in (8.0, 16.5):
        out_d = s_root / "b10" / f"paired_soft_atgl_a{alpha:g}"
        if not (out_d / "test_sealed" / "metrics.json").is_file():
            print(f"\n=== [s2027 b10] Training paired_soft_atgl_a{alpha:g} (4344 upd, 6ep) ===", flush=True)
            train_single_run(
                args, "soft_atgl_paired", docs, props, c_data, rel2id,
                output_dir=out_d, total_updates=4344, batch_size=4,
                init_state=init_state, init_hash=init_hash,
                imputer_cache=imputer_cache, atgl_alpha=alpha, lambda_g=1.0,
                eval_bundles=eval_bundles, eval_every_epochs=2,
            )
            # Attach strict provenance to config.json
            cfg = base_train.read_json(out_d / "config.json")
            cfg["tokenizer_do_lower_case"] = False
            cfg["vocab_sha256"] = vocab_hash
            cfg["imputer_manifest_sha256"] = t_man_hash
            base_train.save_json(out_d / "config.json", cfg)
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", nargs="+", default=["dwie_cased", "hard_atgl_controls", "table7_bert_alphas"],
                   choices=["dwie_cased", "hard_atgl_controls", "table7_bert_alphas"])
    args = p.parse_args()

    tokenizer, vocab_hash = load_verified_cased_tokenizer(BERT_CASED_PATH)
    print(f"Verified cased BERT tokenizer (do_lower_case=False, vocab_sha256={vocab_hash[:16]}).", flush=True)

    if "dwie_cased" in args.jobs:
        run_dwie_cased(tokenizer, vocab_hash)

    if any(j in args.jobs for j in ("hard_atgl_controls", "table7_bert_alphas")):
        rel2id = load_rel2id(REPO_ROOT / "data/processed/rel2id.json")
        e_args = argparse.Namespace(
            data_dir=REPO_ROOT / "data/processed", raw_dir=REPO_ROOT / "data/raw",
            dev_track="audit_split_dev", eval_split="test_sealed",
        )
        t_prep = time.monotonic()
        eval_bundles = {}
        for split in ("audit_split_dev", "dev_clean_499", "test_sealed"):
            g_docs, a_docs = base_train.evaluation_data(e_args, split)
            eval_bundles[split] = (g_docs, a_docs, CachedDocREDataset(g_docs, tokenizer, rel2id, label_mode="rev", max_seq_length=1024))
        print(f"Pre-tokenized Re-DocRED eval splits in {time.monotonic()-t_prep:.1f}s.", flush=True)

        if "hard_atgl_controls" in args.jobs:
            run_hard_atgl_controls(tokenizer, vocab_hash, eval_bundles, rel2id)
        if "table7_bert_alphas" in args.jobs:
            run_table7_bert_alphas(tokenizer, vocab_hash, eval_bundles, rel2id)

    print("\nALL REQUESTED P0 CLOSURE JOBS COMPLETED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
