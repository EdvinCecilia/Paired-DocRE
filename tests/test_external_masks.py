"""Unit tests for Gumbel random vs 9x structured omission masks and zero-leakage guarantees."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_external import (
    apply_omission_mask,
    assign_balanced_folds,
    build_external_audit_manifests,
    compute_long_tail_scores,
    compute_min_sent_dist,
    compute_structured_log_weights,
    exact_deletion_count,
    extract_clean_triples,
    generate_omission_masks,
    recover_audited_doc_labels,
    text_sha256,
)


def _make_synthetic_corpus(num_docs: int = 80) -> list[dict]:
    """Build a synthetic multi-sentence corpus with 4 relations of distinct frequencies."""
    # Sentences 0..4, 6 entity clusters at fixed sentences:
    # E0: sent 0, E1: sent 0 (dist 0 from E0)
    # E2: sent 1 (dist 1 from E0), E3: sent 2 (dist 2 from E0)
    # E4: sent 3 (dist 3 from E0), E5: sent 4 (dist 4 from E0, clipped to 3)
    sents = [[f"w{s}_{k}" for k in range(6)] for s in range(5)]
    docs = []
    for d in range(num_docs):
        vertex_set = [
            [{"name": f"e{e}", "sent_id": sid, "pos": [0, 1], "type": "ENT"}]
            for e, sid in enumerate((0, 0, 1, 2, 3, 4))
        ]
        # Build clear frequency hierarchy:
        # R_HEAD: appears in every doc (2 per doc -> 160)
        # R_MID1: appears in every 2nd doc (2 per doc -> 80)
        # R_MID2: appears in every 4th doc (2 per doc -> 40)
        # R_TAIL: appears in every 8th doc (2 per doc -> 20)
        labels = [
            {"h": 0, "t": 1, "r": "R_HEAD", "evidence": [0]},      # Delta=0, head
            {"h": 0, "t": 4, "r": "R_HEAD", "evidence": [0, 3]},   # Delta=3, head
        ]
        if d % 2 == 0:
            labels.extend([
                {"h": 0, "t": 2, "r": "R_MID1", "evidence": [0, 1]},
                {"h": 0, "t": 5, "r": "R_MID1", "evidence": [0, 4]},
            ])
        if d % 4 == 0:
            labels.extend([
                {"h": 0, "t": 3, "r": "R_MID2", "evidence": [0, 2]},
                {"h": 1, "t": 4, "r": "R_MID2", "evidence": [0, 3]},
            ])
        if d % 8 == 0:
            labels.extend([
                {"h": 0, "t": 1, "r": "R_TAIL", "evidence": [0]},      # Delta=0, tail
                {"h": 0, "t": 4, "r": "R_TAIL", "evidence": [0, 3]},   # Delta=3, tail
            ])
        docs.append({
            "doc_id": d,
            "title": f"syn_{d}",
            "text_sha256": text_sha256([[f"doc{d}"]] + sents),
            "sents": sents,
            "vertexSet": vertex_set,
            "labels": labels,
        })
    assign_balanced_folds(docs)
    return docs


def test_long_tail_rank_scores_ties_and_singleton():
    # Single seen relation -> T_r = 0.0
    freqs, scores = compute_long_tail_scores([(0, 0, "R0", 1), (1, 0, "R0", 1)])
    assert freqs == {"R0": 2}
    assert scores == {"R0": 0.0}

    # Tied frequencies use average ascending rank:
    # R_a=1, R_b=1 (avg rank 1.5), R_c=5 (rank 3.0) across |R_seen|=3 -> denom=2
    triples = [
        (0, 0, "R_a", 1),
        (0, 0, "R_b", 1),
        *[(i, 0, "R_c", 1) for i in range(5)],
    ]
    freqs, scores = compute_long_tail_scores(triples)
    assert freqs == {"R_a": 1, "R_b": 1, "R_c": 5}
    assert math.isclose(scores["R_a"], 1.0 - (1.5 - 1.0) / 2.0, abs_tol=1e-12)
    assert math.isclose(scores["R_b"], 1.0 - (1.5 - 1.0) / 2.0, abs_tol=1e-12)
    assert math.isclose(scores["R_c"], 0.0, abs_tol=1e-12)


def test_distance_and_exact_9x_structured_weight():
    docs = _make_synthetic_corpus(num_docs=80)
    docs_by_id = {d["doc_id"]: d for d in docs}
    triples = extract_clean_triples(docs)
    feats = compute_structured_log_weights(docs_by_id, triples)

    # Check exact clipping at Delta >= 3 -> D = 1.0 and Delta = 0 -> D = 0.0.
    assert compute_min_sent_dist(docs[0], 0, 1) == 0
    assert compute_min_sent_dist(docs[0], 0, 5) == 4
    w = np.exp(feats["log_w"])
    assert math.isclose(float(w.min()), 1.0, rel_tol=1e-12)
    assert math.isclose(float(w.max()), 9.0, rel_tol=1e-12)

    # Verify per-corner exact weights:
    # (Delta=0, R_HEAD) -> w=1; (Delta=3, R_HEAD) -> w=3;
    # (Delta=0, R_TAIL) -> w=3; (Delta=3, R_TAIL) -> w=9.
    triple_to_w = dict(zip(triples, w.tolist()))
    assert math.isclose(triple_to_w[(0, 0, "R_HEAD", 1)], 1.0, rel_tol=1e-12)
    assert math.isclose(triple_to_w[(0, 0, "R_HEAD", 4)], 3.0, rel_tol=1e-12)
    assert math.isclose(triple_to_w[(0, 0, "R_TAIL", 1)], 3.0, rel_tol=1e-12)
    assert math.isclose(triple_to_w[(0, 0, "R_TAIL", 4)], 9.0, rel_tol=1e-12)


def test_exact_deletion_count_k_and_rho_nesting():
    docs = _make_synthetic_corpus(num_docs=80)
    triples = extract_clean_triples(docs)
    n_total = len(triples)
    assert n_total == 300

    masks = generate_omission_masks(docs, rhos=("0.5", "0.3"), seeds=(1337, 2027))
    for seed in ("1337", "2027"):
        for rho in ("0.5", "0.3"):
            expected_k = exact_deletion_count(n_total, rho)
            assert expected_k == int(math.floor(float(rho) * n_total))
            assert masks["runs"][seed][rho]["K"] == expected_k
            for mech in ("random", "structured"):
                entry = masks["runs"][seed][rho]["mechanisms"][mech]
                assert entry["deleted_count"] == expected_k
                assert len(entry["deleted_indices"]) == expected_k
                assert len(set(entry["deleted_indices"])) == expected_k
                assert entry["kept_count"] == n_total - expected_k

        # Coupled Gumbel top-K guarantees rho=0.3 deletions are strictly a subset of rho=0.5!
        for mech in ("random", "structured"):
            del_30 = set(masks["runs"][seed]["0.3"]["mechanisms"][mech]["deleted_indices"])
            del_50 = set(masks["runs"][seed]["0.5"]["mechanisms"][mech]["deleted_indices"])
            assert del_30.issubset(del_50)

    # Non-multiple total count check (e.g., |G| = 101 -> floor(0.5*101)=50, floor(0.3*101)=30)
    assert exact_deletion_count(101, "0.5") == 50
    assert exact_deletion_count(101, "0.3") == 30
    assert exact_deletion_count(10, "0.3") == 3  # guards against float 2.9999999999999996


def test_zero_leakage_and_candidate_space_preservation():
    docs = _make_synthetic_corpus(num_docs=40)
    masks = generate_omission_masks(docs, rhos=("0.5",), seeds=(1337,))
    triples = masks["triples"]
    deleted = masks["runs"]["1337"]["0.5"]["mechanisms"]["structured"]["deleted_indices"]
    deleted_triples = {triples[i] for i in deleted}

    visible_docs, visible_meta = apply_omission_mask(docs, triples, deleted)

    # 1. All documents and entity clusters preserved (even if zero visible positives).
    assert len(visible_docs) == len(docs)
    for orig_doc, vdoc in zip(docs, visible_docs):
        assert vdoc["doc_id"] == orig_doc["doc_id"]
        assert vdoc["sents"] == orig_doc["sents"]
        assert vdoc["vertexSet"] == orig_doc["vertexSet"]
        # 2. No clean/hidden/rev fields or evidence exist in visible docs.
        assert "labels" not in vdoc
        assert "rev_labels" not in vdoc
        for lb in vdoc["orig_labels"]:
            assert set(lb.keys()) == {"h", "t", "r"}
            assert "evidence" not in lb
            assert (vdoc["doc_id"], lb["h"], lb["r"], lb["t"]) not in deleted_triples

    # 3. Visible relation frequencies equal exact counts of visible positives ONLY (not clean).
    recounted = {}
    for vdoc in visible_docs:
        for lb in vdoc["orig_labels"]:
            recounted[lb["r"]] = recounted.get(lb["r"], 0) + 1
    assert visible_meta["visible_rel_freqs"] == recounted
    assert visible_meta["visible_positive_triples"] == len(triples) - len(deleted)

    # 4. Audit recovery reveals clean labels ONLY for audited doc IDs, never unaudited docs.
    audit_manifests = build_external_audit_manifests(docs, budgets=("0.10",), seeds=(1337,))
    audited_ids = set(audit_manifests["seeds"]["1337"]["0.10"]["doc_ids"])
    assert len(audited_ids) == 4
    recovered = recover_audited_doc_labels(visible_docs, docs, audited_ids)
    for rdoc in recovered:
        if rdoc["doc_id"] in audited_ids:
            assert rdoc["rev_labels"] is not None
            assert all(set(lb.keys()) == {"h", "t", "r"} for lb in rdoc["rev_labels"])
        else:
            assert rdoc["rev_labels"] is None


def test_structured_9x_omission_skew_empirical():
    """Verify via Monte Carlo over many seeds that structured deletion strongly skews toward
    cross-sentence long-tail triples and matches theoretical Gumbel-top-K 9x odds ratio."""
    # Construct a balanced 2-corner pool of 1000 triples:
    # 500 same-sentence head (Delta=0, T=0 -> w=1) and 500 cross-sentence tail (Delta=3, T=1 -> w=9)
    # Wait: to have T_tail=1 and T_head=0, let R_HEAD have 600 triples and R_TAIL have 400 triples.
    sents = [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]]
    vertex_set = [
        [{"name": f"e{i}", "sent_id": sid, "pos": [0, 1], "type": "ENT"}]
        for i, sid in enumerate((0, 0, 3, 3))
    ]
    docs = []
    # 200 docs with 3 R_HEAD triples each (600 total, 200 at Delta=0, 400 at Delta=3)
    # and 200 docs with 2 R_TAIL triples each (400 total, 200 at Delta=0, 200 at Delta=3)
    for d in range(200):
        labels = [
            {"h": 0, "t": 1, "r": "R_HEAD"},  # Delta=0, T=0 -> w=1
            {"h": 0, "t": 2, "r": "R_HEAD"},  # Delta=3, T=0 -> w=3
            {"h": 1, "t": 3, "r": "R_HEAD"},  # Delta=3, T=0 -> w=3
            {"h": 1, "t": 0, "r": "R_TAIL"},  # Delta=0, T=1 -> w=3
            {"h": 2, "t": 0, "r": "R_TAIL"},  # Delta=3, T=1 -> w=9
        ]
        docs.append({
            "doc_id": d,
            "title": f"skew_{d}",
            "text_sha256": text_sha256([[f"s{d}"]] + sents),
            "sents": sents,
            "vertexSet": vertex_set,
            "labels": labels,
        })
    assign_balanced_folds(docs)

    seeds = tuple(range(100, 130))  # 30 independent seeds
    masks = generate_omission_masks(docs, rhos=("0.5", "0.3"), seeds=seeds)
    triples = masks["triples"]

    # Track empirical deletion rates at the two extreme corners: (Delta=0, R_HEAD) vs (Delta=3, R_TAIL)
    w1_idx = [i for i, (_d, h, r, t) in enumerate(triples) if r == "R_HEAD" and (h, t) == (0, 1)]
    w9_idx = [i for i, (_d, h, r, t) in enumerate(triples) if r == "R_TAIL" and (h, t) == (2, 0)]

    for rho in ("0.5", "0.3"):
        rand_w1, rand_w9 = [], []
        struct_w1, struct_w9 = [], []
        for s in seeds:
            del_r = set(masks["runs"][str(s)][rho]["mechanisms"]["random"]["deleted_indices"])
            del_s = set(masks["runs"][str(s)][rho]["mechanisms"]["structured"]["deleted_indices"])
            rand_w1.append(sum(i in del_r for i in w1_idx) / len(w1_idx))
            rand_w9.append(sum(i in del_r for i in w9_idx) / len(w9_idx))
            struct_w1.append(sum(i in del_s for i in w1_idx) / len(w1_idx))
            struct_w9.append(sum(i in del_s for i in w9_idx) / len(w9_idx))

        mean_rand_w1, mean_rand_w9 = float(np.mean(rand_w1)), float(np.mean(rand_w9))
        mean_struct_w1, mean_struct_w9 = float(np.mean(struct_w1)), float(np.mean(struct_w9))

        # Under random omission, both corners have deletion rate ~= rho.
        assert abs(mean_rand_w1 - float(rho)) < 0.03
        assert abs(mean_rand_w9 - float(rho)) < 0.03

        # Under structured 9x Gumbel-top-K, survival probability obeys S(w) = exp(-c * w)
        # => log(1 - p(w9)) / log(1 - p(w1)) ~= 9.0 (exact Plackett-Luce / Wallenius limit)!
        assert mean_struct_w9 > mean_struct_w1 + 0.45
        hazard_ratio = math.log(1.0 - mean_struct_w9) / math.log(1.0 - mean_struct_w1)
        assert 7.5 < hazard_ratio < 10.5, f"Expected ~9x hazard ratio for rho={rho}, got {hazard_ratio:.2f}"


def test_real_external_artifacts_if_generated():
    """If data/processed/external/{hacred,dwie} have been generated, sanity-check them too."""
    for corpus in ("hacred", "dwie"):
        cdir = ROOT / "data/processed/external" / corpus
        if not (cdir / "manifest.json").is_file():
            pytest.skip(f"{corpus} processed artifacts not generated yet")
        manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        mask_manifest = json.loads((cdir / "sealed/mask_manifest.json").read_text(encoding="utf-8"))
        n_clean = manifest["total_clean_train_triples"]
        assert n_clean > 0
        assert math.isclose(manifest["min_struct_weight"], 1.0, rel_tol=1e-9)
        # Realized max weight is bounded by exact theoretical 9.0 (can be < 9.0 if the rarest
        # relation has tied min frequency or only occurs at Delta < 3).
        assert 5.0 < manifest["max_struct_weight"] <= 9.0 + 1e-9
        if corpus == "hacred":
            assert math.isclose(manifest["max_struct_weight"], 9.0, rel_tol=1e-9)

        # Verify exact K and structured skew on seed 1337, rho=0.5
        run = mask_manifest["runs"]["1337"]["0.5"]["mechanisms"]
        k_expected = exact_deletion_count(n_clean, "0.5")
        assert run["random"]["deleted_count"] == k_expected
        assert run["structured"]["deleted_count"] == k_expected
        # Structured must delete strictly more cross-sentence (3+) tail triples than same-sentence (0) head!
        s_grid = run["structured"]["stratified"]["grid"]
        assert s_grid["3+"]["tail_T>=0.5"]["rate"] > s_grid["0"]["head_T<0.5"]["rate"] + 0.25

        # Verify zero-leakage on visible train_weak.json
        weak_path = cdir / "visible/structured_rho0.5_seed1337/train_weak.json"
        weak_docs = json.loads(weak_path.read_text(encoding="utf-8"))
        assert len(weak_docs) == manifest["num_train_docs"]
        sample_doc = next(d for d in weak_docs if d["orig_labels"])
        assert "labels" not in sample_doc
        assert "rev_labels" not in sample_doc
        assert "evidence" not in sample_doc["orig_labels"][0]
