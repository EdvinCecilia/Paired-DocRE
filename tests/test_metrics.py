import json

import numpy as np
import pytest

from src.metrics import evaluate_comprehensive, official_score, paired_bootstrap


REL2ID = {"Na": 0, "P1": 1, "P17": 2, "P2": 3, "P27": 4}


def vertex(*mentions):
    return [{"name": name, "sent_id": sent} for name, sent in mentions]


def label(h, t, pid):
    return {"h": h, "t": t, "r": pid, "evidence": []}


def prediction(title, h, t, pid, **fields):
    return {"title": title, "h_idx": h, "t_idx": t, "r": pid, **fields}


def fixture_docs():
    return [
        {"title": "one",
         "vertexSet": [vertex(("Alice", 0), ("Alias", 2)), vertex(("Bob", 0)), vertex(("Cat", 1))],
         "labels": [label(0, 1, "P17"), label(0, 2, "P1"), label(0, 2, "P1")]},
        {"title": "two", "vertexSet": [vertex(("Alice", 0)), vertex(("Dog", 1))],
         "labels": [label(0, 1, "P2")]},
    ]


def test_official_float_arithmetic_duplicate_and_unknown_prediction():
    docs = fixture_docs()
    preds = [
        prediction("one", 0, 1, "P17"), prediction("one", 0, 1, "P17", evidence=[3]),
        prediction("one", 0, 2, "P1"), prediction("two", 0, 1, "P2"),
        prediction("two", 1, 0, "P2"), prediction("unknown", 0, 1, "P17"),
    ]
    orig = [["Alias", "Bob", "P17"], ["Cat", "Alice", "P1"]]
    distant = {("Alice", "Dog", "P2"), ("Alice", "Cat", "P1"), ("Dog", "Alice", "P2")}
    actual = official_score(preds, docs, orig, distant)
    tp, p, g = 3, 5, 3
    precision, recall = 1.0 * tp / p, 1.0 * tp / g
    ign_orig = 1.0 * (tp - 1) / (p - 1 + 1e-5)
    ign_distant = 1.0 * (tp - 2) / (p - 2 + 1e-5)
    expected = {
        "f1": 2.0 * precision * recall / (precision + recall),
        "ign_f1_orig": 2.0 * ign_orig * recall / (ign_orig + recall),
        "ign_f1_distant": 2.0 * ign_distant * recall / (ign_distant + recall),
        "precision": precision,
        "recall": recall,
    }
    assert json.dumps(actual) == json.dumps(expected)
    assert preds[0]["title"] == "one"


def test_official_empty_and_entirely_ignored():
    doc = fixture_docs()[0]
    expected_empty = dict(f1=0, ign_f1_orig=0, ign_f1_distant=0, precision=0, recall=0)
    assert json.dumps(official_score([], [doc], [], [])) == json.dumps(expected_empty)
    result = official_score(
        [prediction("one", 0, 1, "P17")], [doc], [("Alias", "Bob", "P17")], [],
    )
    assert result["f1"] == 2 / 3
    assert result["ign_f1_orig"] == 0
    assert 0 < result["ign_f1_distant"] < result["f1"]


def test_slices_use_same_candidate_filters_for_gold_and_predictions():
    docs = fixture_docs()
    preds = [
        prediction("one", 0, 1, "P17"), prediction("one", 0, 2, "P1"),
        prediction("one", 1, 0, "P1"), prediction("two", 1, 0, "P27"),
    ]
    aligned = [dict(docs[0], orig_labels=[label(0, 1, "P17")])]
    frequencies = {"P1": 1, "P2": 1, "P17": 60, "P27": 100}
    result = evaluate_comprehensive(preds, docs, aligned, [], [], rel2id=REL2ID,
                                    train_relation_freqs=frequencies)
    assert result["intra_f1"] == pytest.approx(2 / 3)
    assert result["inter_f1"] == 0.5
    assert result["long_tail_official_f1"] == 0.5
    assert result["long_tail_bottom50_f1"] == 0.5
    assert result["revised_only_doc_count"] == result["revised_only_support"] == 1
    assert result["revised_only_recall"] == 1
    assert result["revised_only_recall_at_p80"] is None
    assert result["brier"] is result["ece"] is None


def test_bottom50_counts_zero_frequency_and_breaks_ties_by_pid():
    docs = fixture_docs()
    preds = [prediction("one", 0, 2, "P1")]
    metrics = evaluate_comprehensive(preds, docs, None, [], [], rel2id=REL2ID,
                                     train_relation_freqs={"P1": 12, "P2": 12, "P17": 3})
    assert metrics["long_tail_bottom50_f1"] == 0
    metrics = evaluate_comprehensive(preds, docs, None, [], [], rel2id=REL2ID,
                                     train_relation_freqs={"P1": 12, "P2": 12, "P17": 30})
    assert metrics["long_tail_bottom50_f1"] == 1


def test_dense_calibration_includes_scores_below_threshold_and_ignores_na():
    docs = fixture_docs()
    scores = [np.zeros((6, 5)), np.zeros((2, 5))]
    scores[0][0] = [1, 1, 1, 0, 0]
    scores[0][1, 1] = 0.25
    scores[1][0, 3] = 0.5
    aligned = [dict(docs[0], orig_labels=[label(0, 1, "P17")])]
    preds = [prediction("one", 0, 1, "P17")]
    result = evaluate_comprehensive(preds, docs, aligned, [], [],
                                    np.concatenate(scores), target_prec=0.75, rel2id=REL2ID)
    assert result["revised_only_recall"] == 0
    assert result["revised_only_recall_at_p80"] == 1
    assert result["brier"] == (1 + 0.75 ** 2 + 0.5 ** 2) / 32
    assert result["ece"] == (1 + 0.75 + 0.5) / 32
    assert evaluate_comprehensive(
        preds, docs, aligned, [], [], scores, rel2id=REL2ID,
    )["revised_only_recall_at_p80"] is None


def test_revised_only_pr_uses_all_docs_and_keeps_ties_atomic():
    docs = fixture_docs()
    aligned = [dict(docs[0], orig_labels=[label(0, 1, "P17")])]
    preds = [prediction("one", 0, 2, "P1"), prediction("two", 1, 0, "P2")]
    tied_scores = {
        ("one", 0, 2, "P1"): 0.9, ("two", 1, 0, "P2"): 0.9, ("two", 0, 1, "P2"): 0.8,
    }
    assert evaluate_comprehensive(
        preds, docs, aligned, [], [], probs=tied_scores,
    )["revised_only_recall_at_p80"] is None
    tied_scores["two", 1, 0, "P2"] = 0.7
    assert evaluate_comprehensive(
        preds, docs, aligned, [], [], probs=tied_scores,
    )["revised_only_recall_at_p80"] == 1

    equal_scores = [np.full((6, 4), 0.8), np.full((2, 4), 0.8)]
    assert evaluate_comprehensive(
        preds, docs, aligned, [], [], probs=equal_scores, rel2id=REL2ID,
    )["revised_only_recall_at_p80"] is None


def test_mismatched_probabilities_and_invalid_candidate_are_rejected():
    docs = fixture_docs()
    with pytest.raises(ValueError, match="Probability shape"):
        evaluate_comprehensive([], docs, None, [], [], [np.zeros((1, 4))] * 2, rel2id=REL2ID)
    with pytest.raises(ValueError, match="finite"):
        evaluate_comprehensive([], docs, None, [], [], {("one", 0, 1, "P1"): np.nan})
    with pytest.raises(ValueError, match="entity pair"):
        evaluate_comprehensive([prediction("one", 0, 0, "P1")], docs, None, [], [])


def test_paired_bootstrap_recomputes_micro_f1_with_shared_document_draws():
    docs = fixture_docs()
    a = [prediction("one", 0, 1, "P17"), prediction("one", 0, 2, "P1")]
    b = [prediction("two", 0, 1, "P2")]
    assert paired_bootstrap(a, a, docs, 250, 4) == {"delta_f1": 0, "ci_low": 0, "ci_high": 0}
    observed = paired_bootstrap(a, b, docs, 1500, 4)
    assert observed == paired_bootstrap(a, b, docs, 1500, 4)
    assert observed == pytest.approx({"delta_f1": 0.8 - 0.5, "ci_low": -1, "ci_high": 1})
    flipped = paired_bootstrap(b, a, docs, 1500, 4)
    assert flipped["delta_f1"] == -observed["delta_f1"]
    assert flipped["ci_low"] == -observed["ci_high"]
    assert flipped["ci_high"] == -observed["ci_low"]
    assert paired_bootstrap(a, [], docs[:1], 20) == {"delta_f1": 1, "ci_low": 1, "ci_high": 1}
    with pytest.raises(ValueError, match="positive"):
        paired_bootstrap(a, b, docs, 0)
