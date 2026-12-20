#!/usr/bin/env python3
"""Same-teacher Hard-Pseudo-Label vs. Soft-Label control on 30-epoch cased BERT-base (10% budget).

Holds EVERY factor identical to Paired Soft-ATGL (alpha=12, 4,344 updates, batch_size=4,
warm_start_ep24.pt, frozen 5-fold audit_teachers cache, IPW audited stream, document weights
w_d = n_d / mean_n, AdamW schedule, seed & RNG order), changing ONLY the unaudited target
from continuous teacher probabilities m_d in [0, 1] to hard binary pseudo-labels
I[m_d >= threshold] in {0, 1}.

Uses micro_batch_size=2 gradient accumulation + gradient checkpointing so effective batch=4
gradients are mathematically identical while peak VRAM stays ~2.6 GiB on GPU 0.
"""
import argparse
import json
import math
import random
import sys
import time
from itertools import islice
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts import run_bert_30ep as rb
from src import train as base_train
from src.data import collate_docre, load_rel2id
from src.model import ATLOPModel


def load_hard_pseudo_cache(cache_dir: Path, docs, threshold: float):
    """Load frozen teacher m_d cache and binarize to exact hard {0.0, 1.0} pseudo-labels."""
    out = {}
    soft_mass = 0.0
    hard_count = 0.0
    for d in docs:
        with np.load(cache_dir / "docs" / f"{d['doc_id']}.npz", allow_pickle=False) as z:
            arr = z["m_d"].astype(np.float32)
        soft_mass += float(arr.sum())
        hard = (arr >= threshold).astype(np.float32)
        hard_count += float(hard.sum())
        out[d["doc_id"]] = torch.from_numpy(hard)
    stats = {
        "threshold": threshold,
        "mean_soft_mass_per_doc": soft_mass / len(docs),
        "mean_hard_pos_per_doc": hard_count / len(docs),
    }
    return out, stats


def train_hard_pseudo_run(
    args, docs, props, cached_data, rel2id, *,
    output_dir: Path, total_updates: int, batch_size: int, micro_batch_size: int,
    init_state, init_hash: str, imputer_cache: dict, imputer_manifest_path: Path,
    pseudo_stats: dict, atgl_alpha: float, threshold: float,
    dev_bundle: dict,
):
    base_train.seed_everything(args.seed)
    device = torch.device(args.device)
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = ATLOPModel(
        args.model_name_or_path, num_labels=len(rel2id), grad_checkpointing=args.grad_checkpointing,
    ).to(device)
    model.load_state_dict(init_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit = [i for i, d in enumerate(docs) if d["doc_id"] in props]
    audit_set = set(audit)
    pairs = [len(d["vertexSet"]) * (len(d["vertexSet"]) - 1) for d in docs]
    mean_pairs = sum(pairs) / len(pairs)
    audit_rate = len(audit) / len(docs)

    optimizer, scheduler, warmup = rb.build_optimizer(
        model, total_updates,
        encoder_lr=args.encoder_lr, head_lr=args.head_lr,
        weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio,
    )
    updates_per_epoch = math.ceil(len(docs) / batch_size)
    config = rb.build_expected_config(
        args, "hard_pseudo_atgl_paired", docs, props, rel2id,
        total_updates=total_updates, batch_size=batch_size,
        init_hash=init_hash, imputer_manifest_path=imputer_manifest_path,
        atgl_alpha=atgl_alpha, bce_pos_weight=1.0, lambda_g=1.0,
    )
    config["micro_batch_size"] = micro_batch_size
    config["grad_checkpointing"] = args.grad_checkpointing
    config["pseudo_label_threshold"] = threshold
    config["pseudo_label_stats"] = pseudo_stats
    assert config["warmup_updates"] == warmup

    (output_dir / "metrics.json").unlink(missing_ok=True)
    base_train.save_json(output_dir / "config.json", config)

    rng = random.Random(args.seed)
    audit_rng = random.Random(f"audit:{args.seed}")
    unaudited_stream = base_train.shuffled_passes((i for i in range(len(docs)) if i not in audit_set), rng)
    audit_samples = [(i, props[docs[i]["doc_id"]]) for i in audit]

    history = []
    update = 0
    while update < total_updates:
        model.train()
        ep_start = update
        ep_t0 = time.monotonic()
        ep_losses, ep_gnorms = [], []
        while update < min(ep_start + updates_per_epoch, total_updates):
            optimizer.zero_grad(set_to_none=True)

            # 1) Unaudited stream with hard binary pseudo-labels (micro-batched for low VRAM, exact eq. to bs=4)
            u_idxs = list(islice(unaudited_stream, batch_size))
            u_loss_val = 0.0
            if u_idxs:
                scale_u = (1.0 - audit_rate) / len(u_idxs)
                for c0 in range(0, len(u_idxs), micro_batch_size):
                    sub_u = u_idxs[c0:c0 + micro_batch_size]
                    u_batch = collate_docre([cached_data[i] for i in sub_u])
                    u_logits, u_counts = rb.batched_forward(model, u_batch, device, bf16=args.bf16)
                    u_loss = torch.zeros((), device=device)
                    for idx_i, d_logits in zip(sub_u, rb.split_by_doc(u_logits, u_counts)):
                        if pairs[idx_i]:
                            w = pairs[idx_i] / mean_pairs
                            m_hard = imputer_cache[docs[idx_i]["doc_id"]].to(device, non_blocking=True)
                            u_loss = u_loss + (scale_u * w) * rb.compute_doc_loss(
                                "soft_atgl_paired", d_logits, m_hard, atgl_alpha=atgl_alpha, is_soft=False
                            )
                    u_loss.backward()
                    u_loss_val += float(u_loss.detach().item())

            # 2) Audited IPW stream (micro-batched for low VRAM, exact eq. to bs=4)
            a_draws = [audit_rng.choice(audit_samples) for _ in range(batch_size)]
            a_loss_val = 0.0
            scale_a = audit_rate / len(a_draws)
            for c0 in range(0, len(a_draws), micro_batch_size):
                sub_a = a_draws[c0:c0 + micro_batch_size]
                a_batch = collate_docre([cached_data[i] for i, _ in sub_a])
                a_logits, a_counts = rb.batched_forward(model, a_batch, device, bf16=args.bf16)
                a_loss = torch.zeros((), device=device)
                for (idx_i, pi_i), d_logits in zip(sub_a, rb.split_by_doc(a_logits, a_counts)):
                    if pairs[idx_i]:
                        w = pairs[idx_i] / mean_pairs
                        rev = cached_data[idx_i]["rev_labels"][:, 1:].to(device, non_blocking=True)
                        a_loss = a_loss + (scale_a * w / pi_i) * rb.compute_doc_loss(
                            "soft_atgl_paired", d_logits, rev, atgl_alpha=atgl_alpha, is_soft=False
                        )
                a_loss.backward()
                a_loss_val += float(a_loss.detach().item())

            ep_losses.append(a_loss_val + u_loss_val)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            ep_gnorms.append(float(gnorm.detach().item()))
            optimizer.step()
            scheduler.step()
            update += 1

        ep_num = len(history) + 1
        rec = {
            "epoch": ep_num,
            "updates": update,
            "train_loss": float(np.mean(ep_losses)),
            "mean_grad_norm": float(np.mean(ep_gnorms)),
            "max_grad_norm": float(np.max(ep_gnorms)),
            "epoch_sec": round(time.monotonic() - ep_t0, 2),
        }
        if ep_num % 2 == 0 or update == total_updates:
            g_docs, a_docs, c_ds = dev_bundle["audit_split_dev"]
            _, em = rb.evaluate_cached(model, g_docs, a_docs, c_ds, rel2id, args, batch_size=4)
            rec["audit_split_dev"] = {
                k: round(100.0 * em[k], 2)
                for k in ("f1", "ign_f1_orig", "precision", "recall", "inter_f1", "long_tail_bottom50_f1", "revised_only_recall")
                if em.get(k) is not None
            }
            print(
                f"  [hard_pseudo_t{threshold:g} s{args.seed} ep {ep_num:2d} upd {update:4d}] "
                f"loss={rec['train_loss']:.4f} ({rec['epoch_sec']:.1f}s) "
                f"paid_dev:F1={rec['audit_split_dev']['f1']:.2f} P={rec['audit_split_dev']['precision']:.2f} R={rec['audit_split_dev']['recall']:.2f}",
                flush=True,
            )
        else:
            print(
                f"  [hard_pseudo_t{threshold:g} s{args.seed} ep {ep_num:2d} upd {update:4d}] "
                f"loss={rec['train_loss']:.4f} gnorm={rec['mean_grad_norm']:.2f} ({rec['epoch_sec']:.1f}s)",
                flush=True,
            )
        history.append(rec)
        base_train.save_json(output_dir / "history.json", history)

    # Freeze checkpoint strictly before loading/scoring sealed test
    base_train.atomic_write(
        output_dir / "best.pt",
        lambda s: torch.save({"model": model.state_dict(), "config": config, "update": update}, s),
        binary=True,
    )
    elapsed = time.monotonic() - t0
    peak_mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    summary = {
        "variant": "hard_pseudo_atgl_paired",
        "pseudo_label_threshold": threshold,
        "updates": update,
        "elapsed_seconds": round(elapsed, 2),
        "peak_gpu_memory_mb": round(peak_mem / (1024 * 1024), 1),
    }
    base_train.save_json(output_dir / "metrics.json", summary)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1337, 2027])
    p.add_argument("--budget", type=float, default=0.10)
    p.add_argument("--alpha", type=float, default=12.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--finetune-epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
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
    assert tokenizer.tokenize("Barack Obama") == ["Barack", "Obama"]
    print("Verified cased BERT tokenizer (do_lower_case=False).", flush=True)

    # Phase 1: Training (STRICTLY audit_split_dev only; NEVER load test_sealed until checkpoints frozen!)
    g_paid, a_paid = base_train.evaluation_data(args, "audit_split_dev")
    dev_bundle = {"audit_split_dev": (g_paid, a_paid, rb.CachedDocREDataset(g_paid, tokenizer, rel2id, label_mode="rev", max_seq_length=args.max_seq_length))}

    updates_per_epoch = math.ceil(2895 / args.batch_size)
    ft_updates = args.finetune_epochs * updates_per_epoch  # 4,344
    b_tag = f"b{int(round(args.budget * 100))}"
    run_name = f"paired_hard_pseudo_atgl_a{args.alpha:g}_t{args.threshold:g}"

    completed_dirs = []
    for seed in args.seeds:
        args.seed = args.audit_seed = seed
        s_root = args.out_root / f"s{seed}"
        b_root = s_root / b_tag
        out_d = b_root / run_name
        completed_dirs.append((seed, out_d))

        warm_path = s_root / "atlop_orig" / "warm_start_ep24.pt"
        if not warm_path.is_file():
            warm_path = s_root / "atlop_orig" / "warm_start.pt"
        init_hash = base_train.file_digest(warm_path)

        docs, props = base_train.training_pool(args, "soft_atgl_paired")
        t_cache = b_root / "audit_teachers"
        exp_t = rb.expected_teacher_meta(args, props, 1448, args.batch_size, init_hash)
        assert rb.verify_teacher_cache_manifest(
            t_cache, docs, exp_t, model_path=args.model_name_or_path, allow_legacy_provenance=True
        ), f"Teacher cache failed verification: {t_cache}"

        if (out_d / "best.pt").is_file() and (out_d / "metrics.json").is_file():
            print(f"=== [s{seed} {b_tag}] {run_name} already trained; skipping to post-freeze eval ===", flush=True)
            continue

        c_data = rb.CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=args.max_seq_length)
        hard_cache, p_stats = load_hard_pseudo_cache(t_cache, docs, args.threshold)
        print(
            f"\n=== [s{seed} {b_tag}] Training {run_name} ({ft_updates} upd, mbs={args.micro_batch_size}, gckpt={args.grad_checkpointing}) ===",
            flush=True,
        )
        print(f"  Teacher pseudo-label stats: {p_stats}", flush=True)
        w_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
        init_state = w_ckpt["model"]
        del w_ckpt
        train_hard_pseudo_run(
            args, docs, props, c_data, rel2id,
            output_dir=out_d, total_updates=ft_updates,
            batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
            init_state=init_state, init_hash=init_hash,
            imputer_cache=hard_cache, imputer_manifest_path=t_cache / "manifest.json",
            pseudo_stats=p_stats, atgl_alpha=args.alpha, threshold=args.threshold,
            dev_bundle=dev_bundle,
        )
        del init_state, hard_cache, c_data
        torch.cuda.empty_cache()

    # Phase 2: Post-freeze blind evaluation on audit_split_dev, dev_clean_499, and test_sealed
    eval_bundles = dict(dev_bundle)
    for split in ("dev_clean_499", "test_sealed"):
        g_docs, a_docs = base_train.evaluation_data(args, split)
        eval_bundles[split] = (g_docs, a_docs, rb.CachedDocREDataset(g_docs, tokenizer, rel2id, label_mode="rev", max_seq_length=args.max_seq_length))

    device = torch.device(args.device)
    for seed, out_d in completed_dirs:
        ckpt_path = out_d / "best.pt"
        ckpt_sha = base_train.file_digest(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = ATLOPModel(args.model_name_or_path, num_labels=len(rel2id), grad_checkpointing=False).to(device)
        model.load_state_dict(ckpt["model"])
        summary = base_train.read_json(out_d / "metrics.json")
        for split_name, (g_docs, a_docs, c_ds) in eval_bundles.items():
            sp_path = out_d / split_name / "metrics.json"
            gold_sha = base_train.digest(g_docs)
            if sp_path.is_file():
                ex = base_train.read_json(sp_path)
                if ex.get("checkpoint_sha256") == ckpt_sha and ex.get("gold_sha256") == gold_sha:
                    continue
                raise RuntimeError(f"Mismatched existing split hash at {sp_path}")
            preds, em = rb.evaluate_cached(model, g_docs, a_docs, c_ds, rel2id, args, batch_size=4)
            em["eval_split"] = split_name
            em["checkpoint_sha256"] = ckpt_sha
            em["gold_sha256"] = gold_sha
            base_train.save_json(out_d / split_name / ("test_predictions.json" if split_name == "test_sealed" else "dev_predictions.json"), preds)
            base_train.save_json(sp_path, em)
            summary[split_name] = {
                k: round(100.0 * em[k], 2)
                for k in ("f1", "ign_f1_orig", "precision", "recall", "inter_f1", "long_tail_bottom50_f1", "revised_only_recall")
                if em.get(k) is not None
            }
            print(
                f"  >>> BLIND-EVAL [{run_name} s{seed} {split_name}] "
                f"F1={100*em['f1']:.2f} Ign={100*em['ign_f1_orig']:.2f} "
                f"P={100*em['precision']:.2f} R={100*em['recall']:.2f} "
                f"Inter={100*em['inter_f1']:.2f} LT50={100*em['long_tail_bottom50_f1']:.2f} "
                f"RevR={100*(em.get('revised_only_recall') or 0):.2f}",
                flush=True,
            )
        base_train.save_json(out_d / "metrics.json", summary)
        del model, ckpt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
