#!/usr/bin/env python3
"""Verify and score frozen DWIE and HacRED checkpoints on official test splits."""

from __future__ import annotations

import argparse
import ast
import fcntl
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MECHANISMS = ("random", "structured")
METHODS = {
    "dwie": (
        "atlop_orig", "finetune", "finetune_atgl", "finetune_atgl_a3.0",
        "finetune_atgl_a2.0", "soft_atgl_paired", "soft_atgl_paired_a3.0",
        "soft_atgl_paired_a2.0", "atlop_oracle", "atlop_oracle_atgl",
    ),
    "hacred": (
        "atlop_orig", "finetune", "finetune_atgl", "finetune_atgl_a2.5",
        "soft_atgl_paired", "soft_atgl_paired_a2.5", "atlop_oracle", "atlop_oracle_atgl",
    ),
}
ANCHORS = {"dwie": "soft_atgl_paired_a3.0", "hacred": "soft_atgl_paired_a2.5"}
DOC_COUNTS = {"dwie": 100, "hacred": 1500}
DWIE_PARQUET = "data/external/dwie/hf_dfki_dwie/Task_1/train-00000-of-00001.parquet"
DWIE_HASH_INDEX = "data/external/dwie/article_id_to_url.json"
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
DEFAULT_RHO = 0.5
DEFAULT_SEED = 1337


def verify_inputs(corpus, processed):
    from src.train import file_digest, read_json

    source = DWIE_PARQUET if corpus == "dwie" else "data/external/hacred/test.json"
    raw_files = (
        (DWIE_PARQUET, DWIE_HASH_INDEX) if corpus == "dwie"
        else tuple(f"data/external/hacred/{name}.json" for name in ("test", "train", "dev"))
    )
    status = (ROOT / "docs/EXTERNAL_DATA_STATUS.md").read_text(encoding="utf-8")
    hashes = {}
    for relative in (*raw_files, f"data/processed/external/{corpus}/rel2id.json"):
        row = re.search(r"^\| `" + re.escape(relative) + r"`[^|]*\|[^\n]*$", status, re.M)
        published = re.search(r"`([a-f0-9]{64})`", row[0]) if row else None
        actual = file_digest(ROOT / relative)
        if published is None or actual != published[1]:
            raise ValueError(f"SHA-256 differs from EXTERNAL_DATA_STATUS.md: {relative} ({actual})")
        hashes[relative] = actual

    meta = read_json(processed / "test_sealed_meta.json")
    if (meta["source_file"], meta["sha256"], meta["doc_count"]) != (
        source, hashes[source], DOC_COUNTS[corpus]
    ):
        raise ValueError(f"Sealed manifest disagrees with the verified {corpus} source")
    return hashes, meta


def load_dwie_gold(rel2id, processed):
    import pyarrow.parquet as pq
    from scripts.prepare_external import tokenize_dwie_document, text_sha256
    from src.train import read_json

    official_sha1 = {item["id"]: item["hash"] for item in read_json(ROOT / DWIE_HASH_INDEX)}
    rows = pq.read_table(ROOT / DWIE_PARQUET).to_pylist()
    train, test = [], []
    for row in rows:
        if hashlib.sha1(row["content"].encode("utf-8")).hexdigest() != official_sha1.get(row["id"]):
            raise ValueError(f"Official article SHA-1 mismatch: {row['id']}")
        tags = ast.literal_eval(row["tags"]) if isinstance(row["tags"], str) else row["tags"]
        if len({"train", "test"}.intersection(tags)) != 1:
            raise ValueError(f"Unexpected DWIE split tags for {row['id']}: {tags}")
        (test if "test" in tags else train).append(row)
    if (len(train), len(test)) != (702, 100) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected DWIE split counts or duplicate article IDs")
    stats = Counter({
        "docs": len(test), "train_docs": len(train), "official_sha1_matches": len(rows),
        "mentions_aligned": 0, "empty_concepts_dropped": 0, "raw_labels": 0,
        "self_loop_dropped": 0, "unmentioned_endpoint_dropped": 0,
        "unseen_relation_dropped": 0, "duplicate_triples_removed": 0, "clean_labels": 0,
    })
    unseen_raw, unseen_dropped, empty_endpoint_relations = Counter(), Counter(), Counter()
    docs = []
    for row in sorted(test, key=lambda record: record["id"]):
        content = row["content"]
        mentions, concepts = row["mentions"] or [], row["concepts"] or []
        if any(
            not (0 <= m["begin"] < m["end"] <= len(content))
            or content[m["begin"]:m["end"]] != m["text"] for m in mentions
        ):
            raise ValueError(f"Invalid DWIE character mention in {row['id']}")
        sents, vertices, c2v = tokenize_dwie_document(content, mentions, concepts)
        aligned_mentions = sum(map(len, vertices))
        if aligned_mentions != len(mentions):
            raise ValueError(f"DWIE mention lost in {row['id']}")
        stats["mentions_aligned"] += aligned_mentions
        stats["empty_concepts_dropped"] += len(concepts) - len(vertices)
        triples = set()
        for edge in row["relations"] or []:
            h, t, rel = int(edge["s"]), int(edge["o"]), str(edge["p"])
            stats["raw_labels"] += 1
            unknown = rel not in rel2id or rel == "Na"
            if unknown:
                unseen_raw[rel] += 1
            if h == t:
                stats["self_loop_dropped"] += 1
            elif h not in c2v or t not in c2v:
                stats["unmentioned_endpoint_dropped"] += 1
                empty_endpoint_relations[rel] += 1
            elif unknown:
                stats["unseen_relation_dropped"] += 1
                unseen_dropped[rel] += 1
            else:
                triple = (c2v[h], c2v[t], rel)
                stats["duplicate_triples_removed"] += triple in triples
                triples.add(triple)
        stats["clean_labels"] += len(triples)
        docs.append({
            "doc_id": len(docs), "title": row["id"], "text_sha256": text_sha256(sents),
            "sents": sents, "vertexSet": vertices,
            "labels": [{"h": h, "t": t, "r": r} for h, t, r in sorted(triples)],
        })
    train_hashes = {doc["text_sha256"] for doc in read_json(processed / "sealed/clean_train.json")}
    test_hashes = {doc["text_sha256"] for doc in docs}
    train_contents = {row["content"] for row in train}
    return docs, {
        **stats, "unique_texts": len(test_hashes),
        "overlaps": {"train_test": len(train_hashes & test_hashes)},
        "raw_content_train_test_overlap": len(train_contents & {row["content"] for row in test}),
        "unseen_raw_relations": dict(unseen_raw),
        "unseen_relation_drops_by_type": dict(unseen_dropped),
        "empty_endpoint_drops_by_type": dict(empty_endpoint_relations),
    }


def load_hacred_gold(rel2id):
    from scripts.prepare_external import _normalize_hacred_split

    base = ROOT / "data/external/hacred"
    docs, info = _normalize_hacred_split(base / "test.json", rel2id)
    _, train = _normalize_hacred_split(base / "train.json", rel2id, sealed=True)
    _, dev = _normalize_hacred_split(base / "dev.json", rel2id, sealed=True)
    test_hashes = set(info["text_hashes"])
    train_hashes, dev_hashes = set(train["text_hashes"]), set(dev["text_hashes"])
    return docs, {
        **info["stats"], "mentions_aligned": sum(
            len(cluster) for doc in docs for cluster in doc["vertexSet"]
        ),
        "empty_concepts_dropped": 0, "unseen_relation_dropped": 0,
        "train_docs": train["stats"]["docs"], "dev_docs": dev["stats"]["docs"],
        "unique_texts": len(test_hashes), "overlaps": {
            "train_dev": len(train_hashes & dev_hashes),
            "train_test": len(train_hashes & test_hashes),
            "dev_test": len(dev_hashes & test_hashes),
        },
    }


def compute_bootstrap_matrix(labels, preds_by_label, gold_docs, *, primary_label, n_resamples, seed):
    import numpy as np
    from src.metrics import _doc_index, _gold_set, _prediction_set, _validate_keys

    if len(labels) < 2:
        return []
    if n_resamples < 1 or not gold_docs:
        raise ValueError("Bootstrap requires positive resamples and at least one gold document")
    index = _doc_index(gold_docs)
    gold = _gold_set(gold_docs)
    _validate_keys(gold, index)
    gold_counts = Counter(key[0] for key in gold)
    denominators, hits = [], []
    for label in labels:
        predicted = _prediction_set(preds_by_label[label])
        _validate_keys(predicted, index)
        predicted_counts = Counter(key[0] for key in predicted)
        hit_counts = Counter(key[0] for key in predicted & gold)
        denominators.append([gold_counts[title] + predicted_counts[title] for title in index])
        hits.append([hit_counts[title] for title in index])

    rows = np.array(denominators + hits, dtype=np.int64).T.copy()

    def f1(totals):
        denominators, hits = np.split(totals, 2, axis=-1)
        return 2.0 * hits / np.maximum(denominators, 1)

    rng = np.random.default_rng(seed)
    probabilities = np.full(len(index), 1.0 / len(index))
    scores = np.empty((n_resamples, len(labels)))
    chunk_size = max(1, 262144 // len(index))
    for start in range(0, n_resamples, chunk_size):
        end = min(start + chunk_size, n_resamples)
        frequencies = rng.multinomial(len(index), probabilities, size=end - start)
        scores[start:end] = f1(frequencies @ rows)

    observed = f1(rows.sum(axis=0))
    anchor = labels.index(primary_label) if primary_label in labels else 0
    results = []
    for other, label in enumerate(labels):
        if other == anchor:
            continue
        draws = scores[:, anchor] - scores[:, other]
        lower, upper = np.quantile(draws, [0.025, 0.975])
        p_le = float(np.mean(draws <= 0))
        p_ge = float(np.mean(draws >= 0))
        results.append({
            "a": labels[anchor], "b": label,
            "delta_f1": float(observed[anchor] - observed[other]),
            "ci_low": float(lower), "ci_high": float(upper),
            "verdict": "SIG ABOVE" if lower > 0 else "SIG BELOW" if upper < 0 else "Inconclusive",
            "p_boot": min(1.0, 2.0 * min(p_le, p_ge)),
        })
    return results


def checkpoint_root(corpus, mechanism, rho, seed):
    tag = f"rho{rho:g}"
    phase1 = ROOT / "runs/phase1_external" / f"{corpus}_{mechanism}_{tag}_s{seed}"
    suite = ROOT / "runs/seed3407_suite/external" / tag / f"s{seed}" / f"{corpus}_{mechanism}"
    return suite if not phase1.is_dir() and suite.is_dir() else phase1


def evaluate_corpus(corpus, device, *, resume, mechanisms=MECHANISMS, rho=DEFAULT_RHO,
                    seed=DEFAULT_SEED):
    from scripts.run_external import score_external_predictions, visible_relation_freqs
    from scripts.run_final_sealed_eval import load_frozen_model
    from src.data import load_rel2id
    from src.train import digest, file_digest, read_json, save_json

    processed = ROOT / "data/processed/external" / corpus
    out_root = ROOT / "runs/final_sealed_test_external" / corpus
    if (rho, seed) != (DEFAULT_RHO, DEFAULT_SEED):
        out_root = out_root / f"rho{rho:g}_s{seed}"
    checkpoint_roots = {
        mechanism: checkpoint_root(corpus, mechanism, rho, seed) for mechanism in mechanisms
    }
    specs = {
        (mechanism, method): checkpoint_roots[mechanism] / method / "best.pt"
        for mechanism in mechanisms for method in METHODS[corpus]
    }
    for checkpoint in specs.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    source_hashes, meta = verify_inputs(corpus, processed)
    rel2id = load_rel2id(processed / "rel2id.json")
    gold, alignment = (
        load_dwie_gold(rel2id, processed) if corpus == "dwie" else load_hacred_gold(rel2id)
    )
    if (
        len(gold) != meta["doc_count"] or alignment["unique_texts"] != meta["unique_texts"]
        or alignment["overlaps"] != meta["overlaps"]
        or any(count for split, count in alignment["overlaps"].items() if "test" in split)
        or alignment.get("raw_content_train_test_overlap", 0)
    ):
        raise ValueError(f"Unexpected {corpus} test counts or overlap: {alignment}")
    gold_hash = digest(gold)
    print(f"[{corpus}] SHA-256 {json.dumps(source_hashes)}", flush=True)
    print(f"[{corpus}] Alignment {json.dumps(alignment)}", flush=True)
    summary = {
        "source_sha256": source_hashes, "aligned_gold_sha256": gold_hash,
        "alignment": alignment, "n_resamples": N_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "models": {}, "bootstrap": {},
    }
    out_root.mkdir(parents=True, exist_ok=True)
    for mechanism in mechanisms:
        # Separate mechanism runs can share the output tree without scoring or writing
        # the same checkpoint concurrently.
        with (out_root / f".{mechanism}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            weak_path = processed / "visible" / f"{mechanism}_rho{rho:g}_seed{seed}" / "train_weak.json"
            weak_docs = read_json(weak_path)
            weak_hash = file_digest(weak_path)
            freq_by_fold = {}
            metrics_by_method, preds_by_method = {}, {}
            for method in METHODS[corpus]:
                checkpoint = specs[mechanism, method]
                model_dir = out_root / mechanism / method
                pred_path = model_dir / "test_predictions.json"
                metrics_path = model_dir / "metrics.json"
                provenance = {
                    "eval_split": f"{corpus}_test_sealed", "checkpoint": str(checkpoint.relative_to(ROOT)),
                    "checkpoint_sha256": file_digest(checkpoint), "gold_sha256": gold_hash,
                    "visible_train_sha256": weak_hash,
                }
                if resume and pred_path.is_file() and metrics_path.is_file():
                    preds, metrics = read_json(pred_path), read_json(metrics_path)
                    if not all(metrics.get(key) == value for key, value in provenance.items()):
                        raise ValueError(f"Resume provenance mismatch for {model_dir}")
                    if metrics["predictions_sha256"] != digest(preds):
                        raise ValueError(f"Resume predictions digest mismatch for {model_dir}")
                else:
                    print(f"[{corpus}] Scoring {mechanism}/{method}", flush=True)
                    model, tokenizer, args, config = load_frozen_model(checkpoint, rel2id, device, False)
                    suffix = re.search(r"_a(\d+\.\d+)$", method)
                    variant = method[:suffix.start()] if suffix else method
                    if (
                        config["variant"] != variant or config["mechanism"] != mechanism
                        or config["rho"] != rho or config["seed"] != seed or config["mask_seed"] != seed
                        or (suffix and config["atgl_alpha"] != float(suffix[1]))
                    ):
                        raise ValueError(f"Frozen config does not match {checkpoint}")
                    fold = config["val_fold"]
                    if fold not in freq_by_fold:
                        freq_by_fold[fold] = visible_relation_freqs(
                            doc for doc in weak_docs if fold is None or doc["fold"] != fold
                        )
                    freqs = freq_by_fold[fold]
                    preds, metrics = score_external_predictions(
                        model, gold, None, tokenizer, rel2id, args, train_relation_freqs=freqs,
                    )
                    del model
                    metrics.update(
                        **provenance, num_predictions=len(preds), predictions_sha256=digest(preds),
                        atgl_alpha=config["atgl_alpha"], heldout_train_fold=fold,
                        tail_relation_freqs=freqs,
                    )
                    save_json(pred_path, preds)
                    save_json(metrics_path, metrics)
                metrics_by_method[method] = metrics
                preds_by_method[method] = preds
                print(f"[{corpus}] {mechanism}/{method} F1={100*metrics['f1']:.4f}", flush=True)

            summary["models"][mechanism] = metrics_by_method
            summary["bootstrap"][mechanism] = compute_bootstrap_matrix(
                list(METHODS[corpus]), preds_by_method, gold, primary_label=ANCHORS[corpus],
                n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED,
            )
    summary_name = "summary.json" if mechanisms == MECHANISMS else f"summary_{mechanisms[0]}.json"
    save_json(out_root / summary_name, summary)
    print(f"[{corpus}] Saved {out_root / summary_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-frozen-unseal", action="store_true")
    parser.add_argument("--corpus", choices=tuple(METHODS), required=True)
    parser.add_argument("--mechanism", choices=MECHANISMS, help="Evaluate one mechanism only.")
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO, help="Training omission rate.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Training and mask seed.")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed predictions.")
    args = parser.parse_args()
    if not args.confirm_frozen_unseal:
        parser.error("Sealed test access requires --confirm-frozen-unseal")
    if any(os.environ.get(key) != value for key, value in {
        "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }.items()):
        parser.error("Set CUDA_VISIBLE_DEVICES=0, HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1")
    mechanisms = MECHANISMS if args.mechanism is None else (args.mechanism,)
    evaluate_corpus(args.corpus, "cuda:0", resume=args.resume, mechanisms=mechanisms,
                    rho=args.rho, seed=args.seed)


if __name__ == "__main__":
    main()
