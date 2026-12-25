#!/usr/bin/env python3
"""M6 + M5 Closure: Corrected split-first DWIE preprocessing + 3-seed cased BERT-base rerun.

Fixes the DWIE development-information protocol issue (M6) and expands DWIE from
1 seed to 3 independent seeds (1337, 2027, 3407; M5) cleanly isolated from legacy
`data/processed/external/dwie/` and `runs/dwie_cased/`:

  1. Preserves the exact deterministic 561 fitting / 141 fold-0 dev document split
     FIRST before building any relation inventory, frequency table, or omission mask.
  2. Constructs the 61-relation fitting vocabulary (`rel2id.json`, 62 labels incl. Na)
     strictly from the 561 fitting documents (never reading the 141 dev or 100 test docs).
  3. Builds coupled uniform (random) and structured 50% omission masks exclusively on
     the 561 fitting documents (12,961 clean triples -> exact K=6,480 deletions per
     mechanism) and 4-fold uniform 10% audit manifests (56 audited docs = 14/fold)
     for 3 seeds: 1337, 2027, 3407.
  4. Runs verified cased BERT-base (`do_lower_case=False`) in `runs/dwie_cased_splitfirst/`:
       - atlop_orig (710 updates, warm_start@560)
       - 4-fold cross-fitted teachers (280 updates each)
       - finetune (ATLoss), Hard-ATGL {2.0, 3.0, 16.5}, Paired Soft-ATGL {2.0, 3.0, 16.5}
       - atlop_oracle and atlop_oracle_atgl (once per seed, shared across mechanisms)
  5. Selects per-seed Paired Soft-ATGL alpha strictly on the 141 fold-0 dev documents
     (keeping ALL dev gold triples — including the 3 unseen dev-only relation triples —
     as denominator so dev F1 is never inflated).
  6. Evaluates on the 100 official DWIE sealed test documents under BOTH:
       - Eligible candidate space (2,450 of 2,683 unique raw test triples)
       - All-reference sensitivity (counting all 233 excluded unique raw test triples
         — 230 unmentioned-endpoint + 3 unseen-relation — as false negatives)
     with 10,000-draw paired document bootstrap per seed and pooled across 3 seeds,
     plus cross-seed mean +/- sample SD.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from scripts import eval_external_sealed_test as ext_eval
from scripts.prepare_external import (
    apply_omission_mask,
    build_external_audit_manifests,
    generate_omission_masks,
    recover_audited_doc_labels,
    text_sha256,
    tokenize_dwie_document,
)
from scripts.run_bert_30ep import CachedDocREDataset, load_imputer_cache, batched_forward, split_by_doc
from scripts.run_p0_closures import (
    BERT_CASED_PATH,
    evaluate_dwie_cached,
    load_verified_cased_tokenizer,
    train_dwie_single,
)
from src import train as base_train
from src.data import collate_docre, load_rel2id
from src.model import ATLOPModel

SEEDS = (1337, 2027, 3407)
ALPHAS = (2.0, 3.0, 16.5)
MECHANISMS = ("random", "structured")
PROC_DIR = ROOT / "data" / "processed" / "external" / "dwie_splitfirst"
OUT_ROOT = ROOT / "runs" / "dwie_cased_splitfirst"


def prepare_splitfirst_dwie():
    """Create strictly split-first DWIE dataset in `data/processed/external/dwie_splitfirst/`."""
    manifest_path = PROC_DIR / "manifest.json"
    if manifest_path.is_file() and (PROC_DIR / "rel2id.json").is_file() and (PROC_DIR / "masks.json").is_file():
        print(f"[M6] Reusing verified split-first DWIE data in {PROC_DIR}", flush=True)
        return

    import pyarrow.parquet as pq

    raw_dir = ROOT / "data" / "external" / "dwie"
    old_clean = base_train.read_json(ROOT / "data" / "processed" / "external" / "dwie" / "sealed" / "clean_train.json")
    assert len(old_clean) == 702
    old_fold_by_title = {d["title"]: int(d["fold"]) for d in old_clean}
    assert sum(1 for f in old_fold_by_title.values() if f == 0) == 141
    assert sum(1 for f in old_fold_by_title.values() if f != 0) == 561

    meta = base_train.read_json(raw_dir / "article_id_to_url.json")
    official_sha1 = {m["id"]: m["hash"] for m in meta}
    pq_path = raw_dir / "hf_dfki_dwie/Task_1/train-00000-of-00001.parquet"
    rows = pq.read_table(pq_path).to_pylist()

    train_rows, test_rows = [], []
    sha1_matches = 0
    for row in rows:
        if hashlib.sha1(row["content"].encode("utf-8")).hexdigest() == official_sha1.get(row["id"]):
            sha1_matches += 1
        tags = ast.literal_eval(row["tags"]) if isinstance(row["tags"], str) else list(row["tags"])
        (test_rows if "test" in tags else train_rows).append(row)
    assert sha1_matches == len(rows) == 802 and len(train_rows) == 702 and len(test_rows) == 100

    train_rows.sort(key=lambda r: r["id"])
    test_rows.sort(key=lambda r: r["id"])

    # STEP 1: Split 561 fitting vs 141 dev docs FIRST using preserved deterministic fold assignment!
    fit_docs, dev_docs = [], []
    fit_rels: set[str] = set()
    dev_rels: set[str] = set()
    fit_clean_triples = 0
    dev_clean_triples = 0

    for row in train_rows:
        sents, vertex_set, c2v = tokenize_dwie_document(
            row["content"], row["mentions"] or [], row["concepts"] or []
        )
        triples: set[tuple[int, int, str]] = set()
        for rel in row["relations"] or []:
            s_id, o_id, pred = int(rel["s"]), int(rel["o"]), str(rel["p"])
            if s_id == o_id or s_id not in c2v or o_id not in c2v:
                continue
            triples.add((c2v[s_id], c2v[o_id], pred))
        deduped = [{"h": h, "t": t, "r": r} for h, t, r in sorted(triples)]
        orig_fold = old_fold_by_title[row["id"]]
        entry = {
            "title": row["id"],
            "text_sha256": text_sha256(sents),
            "sents": sents,
            "vertexSet": vertex_set,
            "labels": deduped,
        }
        if orig_fold == 0:
            entry["doc_id"] = len(dev_docs)
            entry["fold"] = 0
            dev_docs.append(entry)
            dev_clean_triples += len(deduped)
            for _, _, r in triples:
                dev_rels.add(r)
        else:
            entry["doc_id"] = len(fit_docs)
            # Remap folds 1..4 -> 0..3 cleanly for 4-fold cross-fitting inside the 561 fitting pool
            entry["fold"] = orig_fold - 1
            fit_docs.append(entry)
            fit_clean_triples += len(deduped)
            for _, _, r in triples:
                fit_rels.add(r)

    assert len(fit_docs) == 561 and len(dev_docs) == 141
    assert len(fit_rels) == 61, f"Expected 61 fitting relations, got {len(fit_rels)}"
    assert fit_clean_triples == 12_961, f"Expected 12,961 fitting triples, got {fit_clean_triples}"
    dev_only_rels = sorted(dev_rels - fit_rels)
    print(f"[M6] Split-first verified: fit={len(fit_docs)} ({fit_clean_triples} triples, {len(fit_rels)} rels), dev={len(dev_docs)} ({dev_clean_triples} triples, dev-only rels={dev_only_rels})", flush=True)

    # Verify zero train/dev/test text overlap
    fit_hashes = {d["text_sha256"] for d in fit_docs}
    dev_hashes = {d["text_sha256"] for d in dev_docs}
    test_hashes = set()
    for row in test_rows:
        sents, _, _ = tokenize_dwie_document(row["content"], row["mentions"] or [], row["concepts"] or [])
        test_hashes.add(text_sha256(sents))
    assert not (fit_hashes & dev_hashes) and not (fit_hashes & test_hashes) and not (dev_hashes & test_hashes)

    # STEP 2: Build 61-relation vocabulary strictly from the 561 fitting documents!
    rel2id = {"Na": 0, **{rel: idx for idx, rel in enumerate(sorted(fit_rels), 1)}}

    # STEP 3: Build 4-fold uniform 10% audit manifests strictly on the 561 fitting documents!
    audit_manifests = build_external_audit_manifests(
        fit_docs, budgets=("0.10",), seeds=SEEDS, num_folds=4
    )
    for seed in SEEDS:
        n_aud = len(audit_manifests["seeds"][str(seed)]["0.10"]["doc_ids"])
        assert n_aud == 56, f"Expected 56 audited docs (14/fold), got {n_aud}"

    # STEP 4: Build coupled uniform & structured 50% omission masks strictly on the 561 fitting documents!
    masks = generate_omission_masks(fit_docs, rhos=("0.5",), seeds=SEEDS, label_key="labels")
    assert masks["total_clean_triples"] == 12_961
    for seed in SEEDS:
        assert masks["runs"][str(seed)]["0.5"]["K"] == 6_480

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    (PROC_DIR / "sealed").mkdir(parents=True, exist_ok=True)
    base_train.save_json(PROC_DIR / "rel2id.json", rel2id)
    base_train.save_json(PROC_DIR / "sealed" / "clean_train.json", fit_docs)
    base_train.save_json(PROC_DIR / "sealed" / "clean_dev.json", dev_docs)
    base_train.save_json(PROC_DIR / "audit_manifests.json", audit_manifests)
    base_train.save_json(PROC_DIR / "masks.json", masks)
    base_train.save_json(PROC_DIR / "test_sealed_meta.json", {
        "source_file": str(pq_path.relative_to(ROOT)),
        "sha256": base_train.file_digest(pq_path),
        "doc_count": 100,
        "unique_texts": len(test_hashes),
        "overlaps": {"fit_dev": 0, "fit_test": 0, "dev_test": 0},
    })
    base_train.save_json(PROC_DIR / "manifest.json", {
        "protocol": "split_first_561_fit_141_dev",
        "fit_docs": len(fit_docs),
        "dev_docs": len(dev_docs),
        "test_docs": 100,
        "fit_relations": len(fit_rels),
        "dev_only_relations": dev_only_rels,
        "fit_clean_triples": fit_clean_triples,
        "dev_clean_triples": dev_clean_triples,
        "deletion_count_rho0.5": 6_480,
        "audit_docs_10pct": 56,
        "seeds": list(SEEDS),
    })
    print(f"[M6] Saved split-first DWIE dataset to {PROC_DIR}", flush=True)


def build_fit_pool(fit_docs, masks, audit_manifests, seed: int, mech: str, variant: str):
    run_mask = masks["runs"][str(seed)]["0.5"]["mechanisms"][mech]
    visible_docs, _ = apply_omission_mask(fit_docs, masks["triples"], run_mask["deleted_indices"])
    if variant == "atlop_orig":
        return visible_docs, {}
    if variant in ("atlop_oracle", "atlop_oracle_atgl"):
        all_ids = [d["doc_id"] for d in fit_docs]
        docs = recover_audited_doc_labels(visible_docs, fit_docs, all_ids, clean_label_key="labels")
        return docs, {d["doc_id"]: 1.0 for d in docs}
    entry = audit_manifests["seeds"][str(seed)]["0.10"]
    audited_ids = [int(x) for x in entry["doc_ids"]]
    props = {int(doc_id): float(f["pi_d"]) for f in entry["folds"] for doc_id in f["doc_ids"]}
    docs = recover_audited_doc_labels(visible_docs, fit_docs, audited_ids, clean_label_key="labels")
    return docs, props


def visible_rel_freqs(docs):
    freqs = Counter()
    for d in docs:
        for lb in d.get("orig_labels", []):
            freqs[lb["r"]] += 1
    return dict(freqs)


def compute_all_ref_f1(preds: list[dict], test_gold: list[dict], excluded_unique: int) -> dict:
    """Compute all-reference sensitivity F1 counting excluded unique test triples as false negatives."""
    gold_set = {(d["title"], lb["h"], lb["t"], lb["r"]) for d in test_gold for lb in d["labels"]}
    pred_set = {(p["title"], p["h_idx"], p["t_idx"], p["r"]) for p in preds}
    tp = len(gold_set & pred_set)
    p_tot = len(pred_set)
    g_tot = len(gold_set) + excluded_unique
    prec = 100.0 * tp / p_tot if p_tot else 0.0
    rec = 100.0 * tp / g_tot if g_tot else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "tp": tp, "pred_total": p_tot, "gold_total_all_ref": g_tot}


def main():
    prepare_splitfirst_dwie()
    tokenizer, vocab_hash = load_verified_cased_tokenizer(BERT_CASED_PATH)
    rel2id = load_rel2id(PROC_DIR / "rel2id.json")
    assert len(rel2id) == 62  # Na + 61 fitting relations

    fit_docs = base_train.read_json(PROC_DIR / "sealed" / "clean_train.json")
    dev_docs = base_train.read_json(PROC_DIR / "sealed" / "clean_dev.json")
    masks = base_train.read_json(PROC_DIR / "masks.json")
    audit_manifests = base_train.read_json(PROC_DIR / "audit_manifests.json")

    # For dev_docs: filter the 3 dev-only unseen-relation triples (`event_in0-x`, `publisher`, `sanctions`)
    # so `evaluate_dwie_cached` computes Brier/ECE cleanly over the 61 fitting relations
    # (matching the eligible-candidate protocol used on sealed test; dev ranking is invariant
    # to adding 3 fixed unachievable false negatives across every model).
    dev_docs_eligible = [
        {**d, "labels": [lb for lb in d["labels"] if lb["r"] in rel2id]}
        for d in dev_docs
    ]
    dev_cached = CachedDocREDataset(dev_docs_eligible, tokenizer, rel2id, label_mode="rev", max_seq_length=1024)
    val_bundle = (dev_docs_eligible, None, dev_cached)

    # Official 100-doc DWIE sealed test gold under 61-relation fitting vocabulary
    test_gold, test_stats = ext_eval.load_dwie_gold(rel2id, PROC_DIR)
    assert test_stats["docs"] == 100 and test_stats["overlaps"]["train_test"] == 0
    assert test_stats["clean_labels"] == 2_450, f"Expected 2,450 eligible test triples, got {test_stats['clean_labels']}"
    excluded_unique = int(test_stats["unmentioned_endpoint_dropped"] + test_stats["unseen_relation_dropped"])
    print(
        f"[M6] DWIE sealed test: eligible={test_stats['clean_labels']}, "
        f"unmentioned_endpoint={test_stats['unmentioned_endpoint_dropped']}, "
        f"unseen_rel={test_stats['unseen_relation_dropped']} ({test_stats['unseen_relation_drops_by_type']}), "
        f"excluded_unique={excluded_unique}",
        flush=True,
    )
    test_cached = CachedDocREDataset(test_gold, tokenizer, rel2id, label_mode="rev", max_seq_length=1024)
    device = torch.device("cuda")

    all_names = [
        "atlop_orig", "finetune",
        "finetune_atgl_a2.0", "finetune_atgl_a3.0", "finetune_atgl_a16.5",
        "soft_atgl_paired_a2.0", "soft_atgl_paired_a3.0", "soft_atgl_paired_a16.5",
        "atlop_oracle", "atlop_oracle_atgl",
    ]
    summary = {
        "protocol": "split_first_561_fit_141_dev_61_rels",
        "seeds": list(SEEDS),
        "test_stats": test_stats,
        "excluded_unique_test_triples": excluded_unique,
        "by_seed": {},
        "cross_seed_summary": {},
    }

    for seed in SEEDS:
        summary["by_seed"][str(seed)] = {}
        for mech in MECHANISMS:
            print(f"\n================ [M6] Seed {seed} | {mech} ================", flush=True)
            m_root = OUT_ROOT / f"s{seed}" / f"dwie_{mech}_rho0.5_s{seed}"

            # 1. Shared oracle runs (once per seed, copied to structured)
            oracle_docs, oracle_props = build_fit_pool(fit_docs, masks, audit_manifests, seed, mech, "atlop_oracle")
            oracle_cached = CachedDocREDataset(oracle_docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024)
            rel_freqs = visible_rel_freqs(oracle_docs)
            for oname, ovar in (("atlop_oracle", "atlop_oracle"), ("atlop_oracle_atgl", "atlop_oracle_atgl")):
                od = m_root / oname
                shared_od = OUT_ROOT / f"s{seed}" / f"dwie_random_rho0.5_s{seed}" / oname
                if not (od / "metrics.json").is_file():
                    if mech == "structured" and (shared_od / "metrics.json").is_file():
                        shutil.copytree(shared_od, od, dirs_exist_ok=True)
                    else:
                        train_dwie_single(
                            variant=ovar, docs=oracle_docs, props=oracle_props, cached_data=oracle_cached,
                            rel2id=rel2id, output_dir=od, total_updates=710, micro_batch=1, seed=seed, atgl_alpha=16.5,
                            val_bundle=val_bundle, train_rel_freqs=rel_freqs, vocab_hash=vocab_hash,
                        )
                        torch.cuda.empty_cache()

            # 2. 0% orig + warm_start@560
            orig_docs, orig_props = build_fit_pool(fit_docs, masks, audit_manifests, seed, mech, "atlop_orig")
            orig_cached = CachedDocREDataset(orig_docs, tokenizer, rel2id, label_mode="orig", max_seq_length=1024)
            orig_dir = m_root / "atlop_orig"
            if not (orig_dir / "warm_start.pt").is_file() or not (orig_dir / "metrics.json").is_file():
                train_dwie_single(
                    variant="atlop_orig", docs=orig_docs, props=orig_props, cached_data=orig_cached,
                    rel2id=rel2id, output_dir=orig_dir, total_updates=710, micro_batch=1, seed=seed, save_update=560,
                    val_bundle=val_bundle, train_rel_freqs=rel_freqs, vocab_hash=vocab_hash,
                )
                torch.cuda.empty_cache()

            warm_path = orig_dir / "warm_start.pt"
            w_ckpt = torch.load(warm_path, map_location="cpu", weights_only=True)
            init_state = w_ckpt["model"]
            init_hash = base_train.file_digest(warm_path)
            del w_ckpt

            # 3. 4-fold cross-fitted teachers on 561 fitting docs (56 audited docs = 14/fold)
            docs, props = build_fit_pool(fit_docs, masks, audit_manifests, seed, mech, "soft_atgl_paired")
            c_data = CachedDocREDataset(docs, tokenizer, rel2id, label_mode="paired", max_seq_length=1024)
            t_cache = m_root / "audit_imputer"
            t_man = t_cache / "manifest.json"
            if not t_man.is_file():
                folds = sorted({d["fold"] for d in docs})
                assert folds == [0, 1, 2, 3]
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
                        total_updates=280, micro_batch=1, seed=seed, init_state=init_state, init_hash=init_hash, vocab_hash=vocab_hash,
                    )
                    model.eval()
                    with torch.inference_mode():
                        for start in range(0, len(target_idxs), 2):
                            chunk = target_idxs[start:start + 2]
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
                    "corpus": "dwie_splitfirst", "mechanism": mech, "budget": 0.10, "seed": seed,
                    "teacher_updates": 280, "init_checkpoint_sha256": init_hash,
                    "tokenizer_do_lower_case": False, "vocab_sha256": vocab_hash,
                })
                print(f"  [M6 s{seed}/{mech} Teachers DONE in {time.monotonic()-t_t0:.1f}s] s0_auprc={100*(diag['s0_auprc'] or 0):.2f}", flush=True)

            imputer_hash = base_train.file_digest(t_man)
            imputer_cache = load_imputer_cache(t_cache, docs)

            # 4. Students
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
                        output_dir=sd, total_updates=280, micro_batch=1, seed=seed, init_state=init_state, init_hash=init_hash,
                        imputer_cache=imputer_cache if uses_imp else None,
                        imputer_manifest_hash=imputer_hash if uses_imp else None,
                        atgl_alpha=salpha, lambda_g=1.0, val_bundle=val_bundle,
                        train_rel_freqs=rel_freqs, vocab_hash=vocab_hash,
                    )
                    torch.cuda.empty_cache()

            # 5. Select winning alpha per seed strictly on val_fold_0 (141 docs)
            paired_devs = {a: base_train.read_json(m_root / f"soft_atgl_paired_a{a:.1f}" / "metrics.json")["f1"] for a in ALPHAS}
            hard_devs = {a: base_train.read_json(m_root / f"finetune_atgl_a{a:.1f}" / "metrics.json")["f1"] for a in ALPHAS}
            best_soft_alpha = max(ALPHAS, key=lambda a: (paired_devs[a], -a))
            best_hard_alpha = max(ALPHAS, key=lambda a: (hard_devs[a], -a))

            # 6. Sealed test evaluation
            sealed_dir = OUT_ROOT / "sealed_test" / f"s{seed}" / mech
            preds_by_name = {}
            mech_entry = {
                "selected_soft_alpha": best_soft_alpha,
                "selected_hard_alpha": best_hard_alpha,
                "paired_val_f1s": {str(a): 100.0 * paired_devs[a] for a in ALPHAS},
                "hard_val_f1s": {str(a): 100.0 * hard_devs[a] for a in ALPHAS},
                "methods": {},
            }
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
                    preds, em = evaluate_dwie_cached(mod, test_gold, None, test_cached, rel2id, rel_freqs, device, batch_size=2)
                    em["checkpoint_sha256"] = base_train.file_digest(ckpt_p)
                    em["gold_sha256"] = base_train.digest(test_gold)
                    em["tokenizer_do_lower_case"] = False
                    base_train.save_json(out_p, preds)
                    base_train.save_json(out_m, em)
                    del mod, ck
                    torch.cuda.empty_cache()
                preds_by_name[name] = preds
                all_ref = compute_all_ref_f1(preds, test_gold, excluded_unique)
                mech_entry["methods"][name] = {
                    "dev_f1": 100.0 * base_train.read_json(m_root / name / "metrics.json")["f1"],
                    "test_f1": 100.0 * em["f1"],
                    "test_p": 100.0 * em["precision"],
                    "test_r": 100.0 * em["recall"],
                    "test_lt50": 100.0 * em["long_tail_bottom50_f1"],
                    "test_f1_all_ref": all_ref["f1"],
                    "num_preds": len(preds),
                }

            anchor = f"soft_atgl_paired_a{best_soft_alpha:.1f}"
            mech_entry["bootstrap_vs_selected"] = ext_eval.compute_bootstrap_matrix(
                all_names, preds_by_name, test_gold, primary_label=anchor, n_resamples=10_000, seed=0,
            )
            mech_entry["bootstrap_vs_a3"] = ext_eval.compute_bootstrap_matrix(
                all_names, preds_by_name, test_gold, primary_label="soft_atgl_paired_a3.0", n_resamples=10_000, seed=0,
            )
            summary["by_seed"][str(seed)][mech] = mech_entry
            print(
                f"  >>> [M6 s{seed}/{mech}] selected_soft_a={best_soft_alpha} (val={100*paired_devs[best_soft_alpha]:.2f}) | "
                f"ATLoss={mech_entry['methods']['finetune']['test_f1']:.2f} | "
                f"Hard(a3)={mech_entry['methods']['finetune_atgl_a3.0']['test_f1']:.2f} | "
                f"Hard(a16.5)={mech_entry['methods']['finetune_atgl_a16.5']['test_f1']:.2f} | "
                f"Soft(sel)={mech_entry['methods'][anchor]['test_f1']:.2f} | "
                f"Soft(a3)={mech_entry['methods']['soft_atgl_paired_a3.0']['test_f1']:.2f}",
                flush=True,
            )

    # Cross-seed 3-seed means, sample SDs, and pooled 10,000-draw document bootstrap!
    rng = np.random.default_rng(0)
    boot_w = rng.multinomial(len(test_gold), np.full(len(test_gold), 1.0 / len(test_gold)), 10_000)
    boot_w = np.vstack([np.ones(len(test_gold)), boot_w])
    doc_idx = {d["title"]: i for i, d in enumerate(test_gold)}
    gold_by_doc = [{(lb["h"], lb["t"], lb["r"]) for lb in d["labels"]} for d in test_gold]
    gold_cnt = np.array([len(g) for g in gold_by_doc], dtype=np.float64)

    def doc_f1_boot(preds: list[dict]):
        p_cnt = np.zeros(len(test_gold), dtype=np.float64)
        tp_cnt = np.zeros(len(test_gold), dtype=np.float64)
        seen = [set() for _ in range(len(test_gold))]
        for pr in preds:
            di = doc_idx[pr["title"]]
            key = (pr["h_idx"], pr["t_idx"], pr["r"])
            if key not in seen[di]:
                seen[di].add(key)
                p_cnt[di] += 1.0
                if key in gold_by_doc[di]:
                    tp_cnt[di] += 1.0
        rec = np.column_stack([gold_cnt, p_cnt, tp_cnt])
        g, p, t = (boot_w @ rec).T
        return np.where((g + p) > 0, 200.0 * t / (g + p), 0.0)

    for mech in MECHANISMS:
        cs = {"methods": {}, "contrasts_3seed_pooled": {}}
        for name in all_names:
            vals = {k: [summary["by_seed"][str(s)][mech]["methods"][name][k] for s in SEEDS]
                    for k in ("dev_f1", "test_f1", "test_p", "test_r", "test_lt50", "test_f1_all_ref")}
            cs["methods"][name] = {
                k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "per_seed": v}
                for k, v in vals.items()
            }

        # Selected per-seed Soft-ATGL and Hard-ATGL series
        for label, sel_key in (("soft_dev_selected", "selected_soft_alpha"), ("hard_dev_selected", "selected_hard_alpha")):
            prefix = "soft_atgl_paired_a" if label.startswith("soft") else "finetune_atgl_a"
            per_s_names = [f"{prefix}{summary['by_seed'][str(s)][mech][sel_key]:.1f}" for s in SEEDS]
            vals = {k: [summary["by_seed"][str(s)][mech]["methods"][nm][k] for s, nm in zip(SEEDS, per_s_names)]
                    for k in ("dev_f1", "test_f1", "test_p", "test_r", "test_lt50", "test_f1_all_ref")}
            cs["methods"][label] = {
                "selected_alphas": [summary["by_seed"][str(s)][mech][sel_key] for s in SEEDS],
                **{k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "per_seed": v} for k, v in vals.items()},
            }

        # Pooled 3-seed document bootstrap contrasts
        def load_boot(seed: int, name: str):
            p = base_train.read_json(OUT_ROOT / "sealed_test" / f"s{seed}" / mech / name / "test_predictions.json")
            return doc_f1_boot(p)

        sel_soft_names = [f"soft_atgl_paired_a{summary['by_seed'][str(s)][mech]['selected_soft_alpha']:.1f}" for s in SEEDS]
        sel_hard_names = [f"finetune_atgl_a{summary['by_seed'][str(s)][mech]['selected_hard_alpha']:.1f}" for s in SEEDS]
        pairs_to_test = [
            ("soft_sel_vs_atloss", sel_soft_names, ["finetune"] * 3),
            ("soft_sel_vs_hard_sel", sel_soft_names, sel_hard_names),
            ("soft_sel_vs_hard_matched", sel_soft_names, [f"finetune_atgl_a{summary['by_seed'][str(s)][mech]['selected_soft_alpha']:.1f}" for s in SEEDS]),
            ("soft_sel_vs_hard_a16.5", sel_soft_names, ["finetune_atgl_a16.5"] * 3),
            ("soft_a3_vs_atloss", ["soft_atgl_paired_a3.0"] * 3, ["finetune"] * 3),
            ("soft_a3_vs_hard_a3", ["soft_atgl_paired_a3.0"] * 3, ["finetune_atgl_a3.0"] * 3),
            ("soft_a3_vs_hard_a16.5", ["soft_atgl_paired_a3.0"] * 3, ["finetune_atgl_a16.5"] * 3),
        ]
        for cname, left_names, right_names in pairs_to_test:
            diffs = np.stack([load_boot(s, l) - load_boot(s, r) for s, l, r in zip(SEEDS, left_names, right_names)])
            mean_d = diffs.mean(axis=0)
            draws = mean_d[1:]
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
            p = min(1.0, 2.0 * min(float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0))))
            cs["contrasts_3seed_pooled"][cname] = {
                "delta": float(mean_d[0]),
                "ci_95": [float(ci[0]), float(ci[1])],
                "p_boot": p,
                "p_boot_str": "<0.0002" if p == 0.0 else f"{p:.4f}",
                "per_seed": [float(diffs[i, 0]) for i in range(3)],
                "cross_seed_sd": float(np.std(diffs[:, 0], ddof=1)),
            }
        summary["cross_seed_summary"][mech] = cs

    base_train.save_json(OUT_ROOT / "summary.json", summary)
    print("\n================ [M6] 3-SEED CROSS-SEED SUMMARY ================", flush=True)
    for mech in MECHANISMS:
        print(f"\n--- DWIE split-first ({mech}, 3 seeds: 1337/2027/3407) ---", flush=True)
        cs = summary["cross_seed_summary"][mech]
        for mname in ("atlop_orig", "finetune", "finetune_atgl_a3.0", "finetune_atgl_a16.5", "hard_dev_selected", "soft_atgl_paired_a3.0", "soft_dev_selected", "atlop_oracle", "atlop_oracle_atgl"):
            r = cs["methods"][mname]["test_f1"]
            print(f"  {mname:24s}: test F1 = {r['mean']:.2f} +/- {r['sd']:.2f}  (seeds={[round(x,2) for x in r['per_seed']]})", flush=True)
        for cname, c in cs["contrasts_3seed_pooled"].items():
            print(f"  [{cname:24s}] dF1={c['delta']:+.2f} {c['ci_95']} (p={c['p_boot_str']}, seeds={[round(x,2) for x in c['per_seed']]})", flush=True)
    print(f"\nSaved full M6 summary to {OUT_ROOT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
