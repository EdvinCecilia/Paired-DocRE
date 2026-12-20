"""Prepare external benchmarks (HacRED, DWIE) and Gumbel random vs 9x structured omission masks.

External-benchmark synthetic omission and paired-audit preparation:
- Deduplicated clean training triple set G = {(doc_id, h, r, t)} (non-self, non-Na).
- Minimum sentence distance Delta_i = min_{a in h, c in t} |s(a) - s(c)|,
  D_i = min(Delta_i, 3) / 3.
- Long-tail rank score T_r = 1 - (rank_asc(f_r) - 1) / (|R_seen| - 1) with average ranks
  for ties (and T_r = 0 when |R_seen| <= 1).
- Coupled Gumbel-top-K deletion for K = floor(rho * |G|) with rho in {0.5, 0.3}:
  * Random:     log w_i = 0,                               score = g_i
  * Structured: log w_i = log(3) * D_i + log(3) * T_r,     score = log w_i + g_i
  using the exact same g_i ~ Gumbel(0, 1) per (corpus, seed).
- Strict zero-leakage separation between visible weak views and sealed clean/mask artifacts.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1337, 2027, 3407, 4517, 5627)
RHOS = ("0.5", "0.3")
BUDGETS = ("0.01", "0.02", "0.05", "0.10", "0.20")
FOLDS = 5


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            json.dump(value, target, ensure_ascii=False, separators=(",", ":"))
            target.write("\n")
            target.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def text_sha256(sents: list[list[str]]) -> str:
    return hashlib.sha256(
        json.dumps(sents, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Core Gumbel random vs 9x structured omission mask engine (Section 3)
# ---------------------------------------------------------------------------


def extract_clean_triples(
    docs: list[dict[str, Any]], label_key: str = "labels"
) -> list[tuple[int, int, str, int]]:
    """Return canonical sorted deduplicated clean triples (doc_id, h, r, t)."""
    triples: set[tuple[int, int, str, int]] = set()
    for doc in docs:
        doc_id = doc["doc_id"]
        num_entities = len(doc["vertexSet"])
        for label in doc.get(label_key, ()):
            h, t, r = int(label["h"]), int(label["t"]), str(label["r"])
            if r in {"Na", "NA"}:
                continue
            if not (0 <= h < num_entities and 0 <= t < num_entities):
                raise ValueError(f"Out-of-bounds entity endpoint in doc {doc_id}: {(h, t, r)}")
            if h == t:
                continue
            triples.add((doc_id, h, r, t))
    return sorted(triples, key=lambda item: (item[0], item[1], item[3], item[2]))


def compute_min_sent_dist(doc: dict[str, Any], h: int, t: int) -> int:
    """Compute Delta_i = min_{a in h, c in t} |s(a) - s(c)|."""
    h_sents = sorted({int(m["sent_id"]) for m in doc["vertexSet"][h]})
    t_sents = sorted({int(m["sent_id"]) for m in doc["vertexSet"][t]})
    if not h_sents or not t_sents:
        raise ValueError(f"Empty entity cluster in doc {doc.get('doc_id')}: h={h}, t={t}")
    i = j = 0
    best = abs(h_sents[0] - t_sents[0])
    while i < len(h_sents) and j < len(t_sents):
        diff = h_sents[i] - t_sents[j]
        if diff == 0:
            return 0
        best = min(best, abs(diff))
        if diff < 0:
            i += 1
        else:
            j += 1
    return best


def compute_distance_features(
    docs_by_id: dict[int, dict[str, Any]],
    triples: list[tuple[int, int, str, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (Delta_i int array, D_i = min(Delta_i, 3) / 3 float64 array)."""
    deltas = np.empty(len(triples), dtype=np.int64)
    for idx, (doc_id, h, _r, t) in enumerate(triples):
        deltas[idx] = compute_min_sent_dist(docs_by_id[doc_id], h, t)
    d_vals = np.minimum(deltas, 3).astype(np.float64) / 3.0
    return deltas, d_vals


def compute_long_tail_scores(
    triples: list[tuple[int, int, str, int]],
) -> tuple[dict[str, int], dict[str, float]]:
    """Compute f_r and T_r = 1 - (rank_asc(f_r) - 1) / (|R_seen| - 1), avg rank on ties."""
    freq_counter = Counter(r for _d, _h, r, _t in triples)
    rel_freqs = dict(sorted(freq_counter.items()))
    num_seen = len(rel_freqs)
    if num_seen == 0:
        return {}, {}
    if num_seen == 1:
        only_rel = next(iter(rel_freqs))
        return rel_freqs, {only_rel: 0.0}

    # Group relations by frequency in ascending order to assign 1-indexed average ranks.
    by_freq: dict[int, list[str]] = defaultdict(list)
    for rel, cnt in rel_freqs.items():
        by_freq[cnt].append(rel)

    tail_scores: dict[str, float] = {}
    pos = 1
    denom = float(num_seen - 1)
    for cnt in sorted(by_freq):
        group = by_freq[cnt]
        avg_rank = pos + (len(group) - 1) / 2.0
        t_val = 1.0 - (avg_rank - 1.0) / denom
        for rel in group:
            tail_scores[rel] = float(t_val)
        pos += len(group)
    return rel_freqs, tail_scores


def compute_structured_log_weights(
    docs_by_id: dict[int, dict[str, Any]],
    triples: list[tuple[int, int, str, int]],
) -> dict[str, Any]:
    """Compute Delta_i, D_i, T_r, and log w_i = log(3)*D_i + log(3)*T_r."""
    deltas, d_vals = compute_distance_features(docs_by_id, triples)
    rel_freqs, tail_scores = compute_long_tail_scores(triples)
    t_vals = np.array([tail_scores[r] for _d, _h, r, _t in triples], dtype=np.float64)
    log3 = math.log(3.0)
    log_w = log3 * d_vals + log3 * t_vals
    return {
        "deltas": deltas,
        "D": d_vals,
        "T": t_vals,
        "log_w": log_w,
        "rel_freqs": rel_freqs,
        "tail_scores": tail_scores,
    }


def exact_deletion_count(total_triples: int, rho: str | float) -> int:
    """Compute exact K = floor(rho * |G|) without binary float truncation bugs."""
    return int(total_triples * Decimal(str(rho)))


def _rank_top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the exact K indices with highest score (deterministic tie-break by smaller idx)."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= len(scores):
        return np.arange(len(scores), dtype=np.int64)
    # lexsort sorts ascending by last key first; negate scores so highest score comes first,
    # and break ties by ascending index.
    idx = np.arange(len(scores), dtype=np.int64)
    order = np.lexsort((idx, -scores))
    return order[:k]


def _stratified_stats(
    deltas: np.ndarray,
    t_vals: np.ndarray,
    deleted_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute deletion rates stratified by distance bucket and frequency tail half."""
    dist_buckets = ("0", "1", "2", "3+")
    freq_buckets = ("head_T<0.5", "tail_T>=0.5")

    def _dist_label(delta: int) -> str:
        return str(delta) if delta < 3 else "3+"

    grid: dict[str, dict[str, dict[str, float | int]]] = {
        db: {fb: {"support": 0, "deleted": 0, "rate": 0.0} for fb in freq_buckets}
        for db in dist_buckets
    }
    by_dist = {db: {"support": 0, "deleted": 0, "rate": 0.0} for db in dist_buckets}
    by_freq = {fb: {"support": 0, "deleted": 0, "rate": 0.0} for fb in freq_buckets}

    for delta, t_val, is_del in zip(deltas.tolist(), t_vals.tolist(), deleted_mask.tolist()):
        db = _dist_label(int(delta))
        fb = "tail_T>=0.5" if t_val >= 0.5 else "head_T<0.5"
        d_inc = int(bool(is_del))
        grid[db][fb]["support"] += 1
        grid[db][fb]["deleted"] += d_inc
        by_dist[db]["support"] += 1
        by_dist[db]["deleted"] += d_inc
        by_freq[fb]["support"] += 1
        by_freq[fb]["deleted"] += d_inc

    for table in (by_dist, by_freq):
        for cell in table.values():
            cell["rate"] = cell["deleted"] / cell["support"] if cell["support"] else 0.0
    for row in grid.values():
        for cell in row.values():
            cell["rate"] = cell["deleted"] / cell["support"] if cell["support"] else 0.0

    return {"by_distance": by_dist, "by_freq_half": by_freq, "grid": grid}


def generate_omission_masks(
    docs: list[dict[str, Any]],
    rhos: tuple[str, ...] = RHOS,
    seeds: tuple[int, ...] = SEEDS,
    label_key: str = "labels",
) -> dict[str, Any]:
    """Generate coupled Gumbel random and 9x structured omission masks for all (seed, rho)."""
    docs_by_id = {doc["doc_id"]: doc for doc in docs}
    triples = extract_clean_triples(docs, label_key=label_key)
    feats = compute_structured_log_weights(docs_by_id, triples)
    n_total = len(triples)
    log_w_struct = feats["log_w"]

    masks: dict[str, Any] = {
        "total_clean_triples": n_total,
        "num_docs": len(docs),
        "num_seen_relations": len(feats["rel_freqs"]),
        "clean_rel_freqs": feats["rel_freqs"],
        "tail_scores": feats["tail_scores"],
        "max_struct_weight": float(np.exp(log_w_struct.max())) if n_total else 1.0,
        "min_struct_weight": float(np.exp(log_w_struct.min())) if n_total else 1.0,
        "triples": triples,
        "runs": {},
    }

    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        gumbel = rng.gumbel(loc=0.0, scale=1.0, size=n_total)
        scores_by_mech = {
            "random": gumbel,
            "structured": log_w_struct + gumbel,
        }
        seed_entry: dict[str, Any] = {}
        for rho in rhos:
            rho_str = str(rho)
            k = exact_deletion_count(n_total, rho_str)
            rho_entry: dict[str, Any] = {"K": k, "mechanisms": {}}
            for mech, scores in scores_by_mech.items():
                deleted_idx = _rank_top_k_indices(scores, k)
                deleted_mask = np.zeros(n_total, dtype=bool)
                deleted_mask[deleted_idx] = True
                rho_entry["mechanisms"][mech] = {
                    "deleted_indices": sorted(int(i) for i in deleted_idx.tolist()),
                    "deleted_count": int(deleted_mask.sum()),
                    "kept_count": int(n_total - deleted_mask.sum()),
                    "stratified": _stratified_stats(feats["deltas"], feats["T"], deleted_mask),
                }
            seed_entry[rho_str] = rho_entry
        masks["runs"][str(seed)] = seed_entry
    return masks


def apply_omission_mask(
    docs: list[dict[str, Any]],
    triples: list[tuple[int, int, str, int]],
    deleted_indices: list[int] | set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create a strictly zero-leakage visible training view with evidence and clean fields stripped."""
    deleted_set = set(deleted_indices)
    kept_by_doc: dict[int, list[dict[str, Any]]] = defaultdict(list)
    visible_rel_freqs: Counter[str] = Counter()

    for idx, (doc_id, h, r, t) in enumerate(triples):
        if idx in deleted_set:
            continue
        # Strip evidence and any other auxiliary label fields that could leak hidden facts.
        kept_by_doc[doc_id].append({"h": h, "t": t, "r": r})
        visible_rel_freqs[r] += 1

    visible_docs: list[dict[str, Any]] = []
    zero_pos_docs = 0
    for doc in docs:
        doc_id = doc["doc_id"]
        orig_labels = kept_by_doc.get(doc_id, [])
        if not orig_labels:
            zero_pos_docs += 1
        visible_docs.append({
            "doc_id": doc_id,
            "title": doc["title"],
            "text_sha256": doc["text_sha256"],
            "fold": doc["fold"],
            "sents": doc["sents"],
            "vertexSet": doc["vertexSet"],
            "orig_labels": orig_labels,
        })

    visible_meta = {
        "num_docs": len(visible_docs),
        "zero_positive_docs": zero_pos_docs,
        "visible_positive_triples": sum(len(d["orig_labels"]) for d in visible_docs),
        "visible_rel_freqs": dict(sorted(visible_rel_freqs.items())),
    }
    return visible_docs, visible_meta


def recover_audited_doc_labels(
    visible_docs: list[dict[str, Any]],
    clean_docs: list[dict[str, Any]],
    audited_doc_ids: set[int] | list[int],
    clean_label_key: str = "labels",
) -> list[dict[str, Any]]:
    """Reveal clean labels ONLY for audited doc_ids; unaudited docs keep rev_labels=None."""
    audited = set(audited_doc_ids)
    clean_by_id = {doc["doc_id"]: doc for doc in clean_docs}
    recovered: list[dict[str, Any]] = []
    for vdoc in visible_docs:
        doc_id = vdoc["doc_id"]
        entry = dict(vdoc)
        if doc_id in audited:
            # Strip evidence on recovered clean labels too so schema stays uniform.
            entry["rev_labels"] = [
                {"h": int(lb["h"]), "t": int(lb["t"]), "r": str(lb["r"])}
                for lb in clean_by_id[doc_id][clean_label_key]
            ]
        else:
            entry["rev_labels"] = None
        recovered.append(entry)
    return recovered


# ---------------------------------------------------------------------------
# Audit manifests (identical 5-fold balanced nested design as scripts/prepare.py)
# ---------------------------------------------------------------------------


def build_external_audit_manifests(
    docs: list[dict[str, Any]],
    budgets: tuple[str, ...] = BUDGETS,
    seeds: tuple[int, ...] = SEEDS,
    num_folds: int = FOLDS,
) -> dict[str, Any]:
    """Build nested 5-fold uniform audit manifests shared across mechanisms and rhos."""
    folds = [
        sorted(doc["doc_id"] for doc in docs if doc["fold"] == fold)
        for fold in range(num_folds)
    ]
    runs: dict[str, Any] = {}
    for seed in seeds:
        rng = random.Random(seed)
        permutations = [rng.sample(fold, len(fold)) for fold in folds]
        budget_entries: dict[str, Any] = {}
        for budget in budgets:
            n_total = int(len(docs) * Decimal(budget))
            quotient, remainder = divmod(n_total, num_folds)
            fold_entries = []
            for fold, ids in enumerate(permutations):
                n_k = quotient + (fold < remainder)
                if n_k > len(ids):
                    raise ValueError("Audit quota exceeds fold population")
                fold_entries.append({
                    "fold": fold,
                    "N_k": len(ids),
                    "n_k": n_k,
                    "pi_d": n_k / len(ids) if ids else 0.0,
                    "doc_ids": ids[:n_k],
                })
            budget_entries[budget] = {
                "n_total": n_total,
                "doc_ids": sorted(doc_id for f in fold_entries for doc_id in f["doc_ids"]),
                "folds": fold_entries,
            }
        runs[str(seed)] = budget_entries
    return {
        "num_docs": len(docs),
        "num_folds": num_folds,
        "seeds": runs,
    }


def assign_balanced_folds(docs: list[dict[str, Any]], num_folds: int = FOLDS) -> None:
    """Assign deterministic 5-fold indices balanced by (text_sha256, doc_id)."""
    for idx, doc in enumerate(sorted(docs, key=lambda d: (d["text_sha256"], d["doc_id"]))):
        doc["fold"] = idx % num_folds


# ---------------------------------------------------------------------------
# HacRED normalization (official char-level JSONL -> DocRED schema)
# ---------------------------------------------------------------------------


def _normalize_hacred_split(
    jsonl_path: Path, rel2id: dict[str, int], sealed: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    stats = Counter()
    text_hashes: list[str] = []

    with jsonl_path.open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            sents = raw["sents_char"]
            vertex_set = raw["vertex_char"]
            digest = text_sha256(sents)
            text_hashes.append(digest)
            stats["docs"] += 1

            # Validate every mention span is in bounds.
            for cluster in vertex_set:
                if not cluster:
                    raise ValueError(f"Empty entity cluster in HacRED doc {raw['id']}")
                for m in cluster:
                    sid = int(m["sent_id"])
                    st, ed = int(m["pos"][0]), int(m["pos"][1])
                    if not (0 <= sid < len(sents) and 0 <= st < ed <= len(sents[sid])):
                        raise ValueError(f"Out-of-bounds span in HacRED doc {raw['id']}: {m}")

            if sealed:
                continue

            triples: set[tuple[int, int, str]] = set()
            raw_labels = raw.get("labels_char", [])
            stats["raw_labels"] += len(raw_labels)
            for lb in raw_labels:
                h, t, r = int(lb["h"]), int(lb["t"]), str(lb["r"])
                if h == t:
                    stats["self_loop_dropped"] += 1
                    continue
                if not (0 <= h < len(vertex_set) and 0 <= t < len(vertex_set)):
                    raise ValueError(f"Invalid endpoints in HacRED doc {raw['id']}: {lb}")
                if r not in rel2id or r == "Na":
                    raise ValueError(f"Unknown relation in HacRED doc {raw['id']}: {r}")
                triples.add((h, t, r))
            deduped = [{"h": h, "t": t, "r": r} for h, t, r in sorted(triples)]
            stats["clean_labels"] += len(deduped)
            docs.append({
                "doc_id": len(docs),
                "title": f"hacred_{raw['id']}",
                "source_id": raw["id"],
                "text_sha256": digest,
                "sents": sents,
                "vertexSet": vertex_set,
                "labels": deduped,
            })

    if not sealed:
        stats["duplicate_triples_removed"] = (
            stats["raw_labels"] - stats["self_loop_dropped"] - stats["clean_labels"]
        )
    return docs, {"stats": dict(stats), "text_hashes": text_hashes}


def prepare_hacred(
    raw_dir: Path,
    out_dir: Path,
    rhos: tuple[str, ...] = RHOS,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    raw_rel2id = read_json(raw_dir / "rel2id.json")
    rel2id = {"Na": 0}
    for rel, idx in sorted(raw_rel2id.items(), key=lambda kv: kv[1]):
        if rel in {"NA", "Na"}:
            continue
        rel2id[rel] = len(rel2id)

    train_docs, train_info = _normalize_hacred_split(raw_dir / "train.json", rel2id, sealed=False)
    dev_docs, dev_info = _normalize_hacred_split(raw_dir / "dev.json", rel2id, sealed=False)
    _, test_info = _normalize_hacred_split(raw_dir / "test.json", rel2id, sealed=True)

    train_hashes = set(train_info["text_hashes"])
    dev_hashes = set(dev_info["text_hashes"])
    test_hashes = set(test_info["text_hashes"])
    overlaps = {
        "train_dev": len(train_hashes & dev_hashes),
        "train_test": len(train_hashes & test_hashes),
        "dev_test": len(dev_hashes & test_hashes),
    }
    if overlaps["train_test"] or overlaps["dev_test"]:
        raise ValueError(f"Unexpected test exact overlap in HacRED: {overlaps}")

    # Mirror scripts/prepare.py: isolate exact train-dev sents_char overlaps from dev.
    dev_clean, dev_removed = [], []
    for doc in dev_docs:
        if doc["text_sha256"] in train_hashes:
            dev_removed.append({
                "title": doc["title"],
                "source_id": doc["source_id"],
                "text_sha256": doc["text_sha256"],
            })
        else:
            dev_clean.append(doc)
    for new_id, doc in enumerate(dev_clean):
        doc["doc_id"] = new_id

    assign_balanced_folds(train_docs, num_folds=FOLDS)
    audit_manifests = build_external_audit_manifests(train_docs, budgets=BUDGETS, seeds=seeds)
    masks = generate_omission_masks(train_docs, rhos=rhos, seeds=seeds, label_key="labels")

    return _write_external_corpus(
        corpus_name="hacred",
        out_dir=out_dir,
        rel2id=rel2id,
        train_docs=train_docs,
        dev_docs=dev_clean,
        test_sealed_meta={
            "source_file": str((raw_dir / "test.json").relative_to(ROOT)),
            "sha256": file_sha256(raw_dir / "test.json"),
            "doc_count": test_info["stats"]["docs"],
            "unique_texts": len(test_hashes),
            "overlaps": overlaps,
        },
        audit_manifests=audit_manifests,
        masks=masks,
        extra_manifest={
            "raw_files_sha256": {
                name: file_sha256(raw_dir / name)
                for name in ("train.json", "dev.json", "test.json", "rel2id.json")
            },
            "train_stats": train_info["stats"],
            "dev_stats": dev_info["stats"],
            "dev_removed": dev_removed,
            "exact_text_overlaps": overlaps,
        },
    )


# ---------------------------------------------------------------------------
# DWIE normalization (HF DFKI-SLT/DWIE parquet verified vs official SHA-1 -> DocRED schema)
# ---------------------------------------------------------------------------

SENT_BOUNDARY_RE = re.compile(r"(?:\n+|(?<=[.!?])\s+)")
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?|[^\sA-Za-z0-9]")


def tokenize_dwie_document(
    content: str,
    mentions: list[dict[str, Any]],
    concepts: list[dict[str, Any]],
) -> tuple[list[list[str]], list[list[dict[str, Any]]], dict[int, int]]:
    """Deterministically sentence-split and tokenize DWIE content preserving 100% of mentions."""
    mention_spans = [(int(m["begin"]), int(m["end"])) for m in mentions]

    # 1. Split into sentence character spans without ever splitting inside a mention.
    split_points = [0]
    for match in SENT_BOUNDARY_RE.finditer(content):
        cut = match.end()
        if any(b < cut < e for b, e in mention_spans):
            continue
        split_points.append(cut)
    split_points.append(len(content))

    sent_char_ranges: list[tuple[int, int]] = []
    for start, end in zip(split_points, split_points[1:]):
        if content[start:end].strip():
            sent_char_ranges.append((start, end))

    # 2. Tokenize each sentence while forcing all mention boundaries to be exact token boundaries.
    sents: list[list[str]] = []
    sent_token_spans: list[list[tuple[int, int]]] = []
    for s_start, s_end in sent_char_ranges:
        boundaries = {s_start, s_end}
        for b, e in mention_spans:
            if s_start <= b < e <= s_end:
                boundaries.add(b)
                boundaries.add(e)
        ordered = sorted(boundaries)
        tokens: list[str] = []
        spans: list[tuple[int, int]] = []
        for seg_start, seg_end in zip(ordered, ordered[1:]):
            segment = content[seg_start:seg_end]
            for tok in WORD_TOKEN_RE.finditer(segment):
                tokens.append(tok.group(0))
                spans.append((seg_start + tok.start(), seg_start + tok.end()))
        if tokens:
            sents.append(tokens)
            sent_token_spans.append(spans)

    # 3. Map each mention [begin, end) onto (sent_id, [start_tok, end_tok)).
    concept_types: dict[int, str] = {}
    for c in concepts:
        tags = c.get("tags") or []
        type_tags = [tg.split("::", 1)[1] for tg in tags if str(tg).startswith("type::")]
        concept_types[int(c["concept"])] = type_tags[0] if type_tags else "MISC"

    mentions_by_concept: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for m in mentions:
        b, e = int(m["begin"]), int(m["end"])
        cid = int(m["concept"])
        mapped = None
        for sid, spans in enumerate(sent_token_spans):
            if spans[0][0] <= b and e <= spans[-1][1]:
                tok_start = tok_end = None
                for tidx, (ts, te) in enumerate(spans):
                    if ts >= b and tok_start is None:
                        tok_start = tidx
                    if te <= e:
                        tok_end = tidx + 1
                if tok_start is not None and tok_end is not None and tok_start < tok_end:
                    mapped = (sid, [tok_start, tok_end])
                    break
        if mapped is None:
            raise ValueError(f"Failed to align DWIE mention {(b, e, m.get('text'))}")
        mentions_by_concept[cid].append({
            "name": m["text"],
            "sent_id": mapped[0],
            "pos": mapped[1],
            "type": concept_types.get(cid, "MISC"),
        })

    # 4. Build compact vertexSet keeping only concepts with >= 1 textual mention.
    concept_to_vertex: dict[int, int] = {}
    vertex_set: list[list[dict[str, Any]]] = []
    for c in sorted(concepts, key=lambda item: int(item["concept"])):
        cid = int(c["concept"])
        cluster = mentions_by_concept.get(cid)
        if not cluster:
            continue
        concept_to_vertex[cid] = len(vertex_set)
        vertex_set.append(cluster)

    return sents, vertex_set, concept_to_vertex


def prepare_dwie(
    raw_dir: Path,
    out_dir: Path,
    rhos: tuple[str, ...] = RHOS,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = read_json(raw_dir / "article_id_to_url.json")
    official_sha1 = {m["id"]: m["hash"] for m in meta}
    pq_path = raw_dir / "hf_dfki_dwie/Task_1/train-00000-of-00001.parquet"
    rows = pq.read_table(pq_path).to_pylist()

    train_rows, test_rows = [], []
    sha1_matches = 0
    for row in rows:
        if hashlib.sha1(row["content"].encode("utf-8")).hexdigest() == official_sha1.get(row["id"]):
            sha1_matches += 1
        tags = ast.literal_eval(row["tags"]) if isinstance(row["tags"], str) else list(row["tags"])
        if "test" in tags:
            test_rows.append(row)
        elif "train" in tags:
            train_rows.append(row)
        else:
            raise ValueError(f"Unexpected DWIE split tags for {row['id']}: {tags}")

    if sha1_matches != len(rows) or len(train_rows) != 702 or len(test_rows) != 100:
        raise ValueError(
            f"Unexpected DWIE verification counts: sha1={sha1_matches}/{len(rows)}, "
            f"train={len(train_rows)}, test={len(test_rows)}"
        )

    # Sort deterministically by article id.
    train_rows.sort(key=lambda r: r["id"])
    test_rows.sort(key=lambda r: r["id"])

    train_docs: list[dict[str, Any]] = []
    train_stats = Counter()
    seen_train_rels: set[str] = set()

    for row in train_rows:
        sents, vertex_set, c2v = tokenize_dwie_document(
            row["content"], row["mentions"] or [], row["concepts"] or []
        )
        train_stats["docs"] += 1
        train_stats["mentions_aligned"] += sum(len(c) for c in vertex_set)
        train_stats["empty_concepts_dropped"] += len(row["concepts"] or []) - len(vertex_set)

        triples: set[tuple[int, int, str]] = set()
        raw_rels = row["relations"] or []
        train_stats["raw_labels"] += len(raw_rels)
        for rel in raw_rels:
            s_id, o_id, pred = int(rel["s"]), int(rel["o"]), str(rel["p"])
            if s_id == o_id:
                train_stats["self_loop_dropped"] += 1
                continue
            if s_id not in c2v or o_id not in c2v:
                train_stats["unmentioned_endpoint_dropped"] += 1
                continue
            triples.add((c2v[s_id], c2v[o_id], pred))
            seen_train_rels.add(pred)
        deduped = [{"h": h, "t": t, "r": r} for h, t, r in sorted(triples)]
        train_stats["clean_labels"] += len(deduped)
        train_docs.append({
            "doc_id": len(train_docs),
            "title": row["id"],
            "text_sha256": text_sha256(sents),
            "sents": sents,
            "vertexSet": vertex_set,
            "labels": deduped,
        })

    train_stats["duplicate_triples_removed"] = (
        train_stats["raw_labels"]
        - train_stats["self_loop_dropped"]
        - train_stats["unmentioned_endpoint_dropped"]
        - train_stats["clean_labels"]
    )

    # Build rel2id strictly from training relations (never touching test labels!).
    rel2id = {"Na": 0, **{rel: idx for idx, rel in enumerate(sorted(seen_train_rels), 1)}}

    # Sealed test verification: tokenize text/mentions only, never read test relations.
    test_hashes: list[str] = []
    for row in test_rows:
        sents, _vertex_set, _c2v = tokenize_dwie_document(
            row["content"], row["mentions"] or [], row["concepts"] or []
        )
        test_hashes.append(text_sha256(sents))

    train_hash_set = {d["text_sha256"] for d in train_docs}
    test_hash_set = set(test_hashes)
    overlaps = {"train_test": len(train_hash_set & test_hash_set)}
    if overlaps["train_test"]:
        raise ValueError(f"Unexpected DWIE train/test overlap: {overlaps}")

    assign_balanced_folds(train_docs, num_folds=FOLDS)
    audit_manifests = build_external_audit_manifests(train_docs, budgets=BUDGETS, seeds=seeds)
    masks = generate_omission_masks(train_docs, rhos=rhos, seeds=seeds, label_key="labels")

    return _write_external_corpus(
        corpus_name="dwie",
        out_dir=out_dir,
        rel2id=rel2id,
        train_docs=train_docs,
        dev_docs=None,
        test_sealed_meta={
            "source_file": str(pq_path.relative_to(ROOT)),
            "sha256": file_sha256(pq_path),
            "doc_count": len(test_rows),
            "unique_texts": len(test_hash_set),
            "overlaps": overlaps,
        },
        audit_manifests=audit_manifests,
        masks=masks,
        extra_manifest={
            "raw_files_sha256": {
                "article_id_to_url.json": file_sha256(raw_dir / "article_id_to_url.json"),
                "hf_dfki_dwie/Task_1/train-00000-of-00001.parquet": file_sha256(pq_path),
            },
            "official_sha1_matches": f"{sha1_matches}/{len(rows)}",
            "train_stats": dict(train_stats),
            "exact_text_overlaps": overlaps,
        },
    )


def _write_external_corpus(
    corpus_name: str,
    out_dir: Path,
    rel2id: dict[str, int],
    train_docs: list[dict[str, Any]],
    dev_docs: list[dict[str, Any]] | None,
    test_sealed_meta: dict[str, Any],
    audit_manifests: dict[str, Any],
    masks: dict[str, Any],
    extra_manifest: dict[str, Any],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "rel2id.json", rel2id)
    write_json(out_dir / "audit_manifests.json", audit_manifests)
    write_json(out_dir / "test_sealed_meta.json", test_sealed_meta)
    if dev_docs is not None:
        write_json(out_dir / "dev.json", dev_docs)

    # Sealed artifacts: clean ground truth + full mask indices & clean frequencies.
    sealed_dir = out_dir / "sealed"
    write_json(sealed_dir / "clean_train.json", train_docs)
    # Persist compact mask manifest (omit redundant triple payload inside manifest;
    # store canonical triple list separately in sealed/clean_triples.json).
    triples = masks["triples"]
    write_json(sealed_dir / "clean_triples.json", triples)
    mask_manifest = {k: v for k, v in masks.items() if k != "triples"}
    write_json(sealed_dir / "mask_manifest.json", mask_manifest)

    # Visible weak views: strictly zero hidden labels / clean frequencies / evidence.
    visible_summaries: dict[str, Any] = {}
    for seed_str, seed_entry in masks["runs"].items():
        for rho_str, rho_entry in seed_entry.items():
            for mech, mech_entry in rho_entry["mechanisms"].items():
                run_tag = f"{mech}_rho{rho_str}_seed{seed_str}"
                vis_dir = out_dir / "visible" / run_tag
                visible_docs, visible_meta = apply_omission_mask(
                    train_docs, triples, mech_entry["deleted_indices"]
                )
                write_json(vis_dir / "train_weak.json", visible_docs)
                write_json(vis_dir / "visible_meta.json", visible_meta)
                visible_summaries[run_tag] = {
                    "K_deleted": mech_entry["deleted_count"],
                    "visible_positives": visible_meta["visible_positive_triples"],
                    "zero_positive_docs": visible_meta["zero_positive_docs"],
                    "train_weak_sha256": file_sha256(vis_dir / "train_weak.json"),
                }

    manifest = {
        "corpus": corpus_name,
        "num_relations_excl_na": len(rel2id) - 1,
        "num_train_docs": len(train_docs),
        "num_dev_docs": len(dev_docs) if dev_docs is not None else 0,
        "num_test_docs": test_sealed_meta["doc_count"],
        "total_clean_train_triples": masks["total_clean_triples"],
        "max_struct_weight": masks["max_struct_weight"],
        "min_struct_weight": masks["min_struct_weight"],
        "processed_sha256": {
            "rel2id.json": file_sha256(out_dir / "rel2id.json"),
            "audit_manifests.json": file_sha256(out_dir / "audit_manifests.json"),
            "test_sealed_meta.json": file_sha256(out_dir / "test_sealed_meta.json"),
            "sealed/clean_train.json": file_sha256(sealed_dir / "clean_train.json"),
            "sealed/mask_manifest.json": file_sha256(sealed_dir / "mask_manifest.json"),
        },
        "visible_runs": visible_summaries,
        **extra_manifest,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=("hacred", "dwie"),
        default=("hacred", "dwie"),
    )
    parser.add_argument("--raw-external-dir", type=Path, default=ROOT / "data/external")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/external")
    parser.add_argument("--rhos", nargs="+", default=list(RHOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()

    rhos = tuple(str(r) for r in args.rhos)
    seeds = tuple(int(s) for s in args.seeds)

    for corpus in args.corpora:
        if corpus == "hacred":
            manifest = prepare_hacred(
                args.raw_external_dir / "hacred",
                args.output_dir / "hacred",
                rhos=rhos,
                seeds=seeds,
            )
        else:
            manifest = prepare_dwie(
                args.raw_external_dir / "dwie",
                args.output_dir / "dwie",
                rhos=rhos,
                seeds=seeds,
            )
        print(
            f"[{corpus}] train_docs={manifest['num_train_docs']} "
            f"clean_triples={manifest['total_clean_train_triples']} "
            f"rels={manifest['num_relations_excl_na']} "
            f"struct_w_range=[{manifest['min_struct_weight']:.2f}, {manifest['max_struct_weight']:.2f}]"
        )


if __name__ == "__main__":
    main()
