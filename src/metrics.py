"""Document-level relation metrics, calibration, and paired inference."""

from collections import Counter
from collections.abc import Mapping

import numpy as np

from .data import canonical_pairs, min_sentence_distance

HEAD_PIDS = frozenset("P17 P131 P27 P150 P175 P577 P463 P527 P495 P361".split())
ECE_BINS = 15


def _key(record, title):
    if "h_idx" in record:
        return title, record["h_idx"], record["t_idx"], record["r"]
    return title, record["h"], record["t"], record["r"]


def _prediction_set(preds):
    return {_key(prediction, prediction["title"]) for prediction in preds}


def _gold_set(docs, label_key=None):
    return {
        _key(label, doc["title"])
        for doc in docs
        for label in doc[label_key or ("rev_labels" if "rev_labels" in doc else "labels")]
    }


def _harmonic(precision, recall):
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0


def _official_counts(predicted, gold, docs, orig_facts, distant_facts):
    if not predicted:
        return dict.fromkeys(("f1", "ign_f1_orig", "ign_f1_distant", "precision", "recall"), 0)
    correct = predicted & gold
    tp, p, g = len(correct), len(predicted), len(gold)
    precision = 1.0 * tp / p
    recall = 1.0 * tp / g if g else 0
    orig_ignored = distant_ignored = 0
    vertices = {doc["title"]: doc["vertexSet"] for doc in docs}
    for title, h, t, pid in correct:
        names = [(head["name"], tail["name"], pid)
                 for head in vertices[title][h] for tail in vertices[title][t]]
        orig_ignored += any(fact in orig_facts for fact in names)
        distant_ignored += any(fact in distant_facts for fact in names)
    ign_p_orig = 1.0 * (tp - orig_ignored) / (p - orig_ignored + 1e-5)
    ign_p_distant = 1.0 * (tp - distant_ignored) / (p - distant_ignored + 1e-5)
    return {
        "f1": _harmonic(precision, recall),
        "ign_f1_orig": _harmonic(ign_p_orig, recall),
        "ign_f1_distant": _harmonic(ign_p_distant, recall),
        "precision": precision,
        "recall": recall,
    }


def _fact_set(facts):
    return facts if isinstance(facts, (set, frozenset)) else set(map(tuple, facts))


def official_score(preds, gold_docs, train_facts_orig, train_facts_distant):
    """Score unique directed triples with the official Ign-F1 arithmetic."""
    docs = list(gold_docs)
    return _official_counts(
        _prediction_set(preds), _gold_set(docs), docs,
        _fact_set(train_facts_orig), _fact_set(train_facts_distant),
    )


def _doc_index(docs):
    by_title = {doc["title"]: doc for doc in docs}
    if len(by_title) != len(docs):
        raise ValueError("Gold document titles must be unique")
    return by_title


def _validate_keys(keys, docs):
    for title, h, t, _ in keys:
        if title not in docs:
            raise ValueError(f"Unknown document title: {title}")
        entities = len(docs[title]["vertexSet"])
        if not (0 <= h < entities and 0 <= t < entities and h != t):
            raise ValueError(f"Invalid entity pair for {title}: {(h, t)}")


def _slice_f1(predicted, gold, include):
    facet_pred = {key for key in predicted if include(key)}
    facet_gold = {key for key in gold if include(key)}
    size = len(facet_pred) + len(facet_gold)
    return 2.0 * len(facet_pred & facet_gold) / size if size else None


def _recall_at_precision(scores, correct, revised, support, target):
    if not support or len(scores) == 0:
        return None
    total_correct = np.count_nonzero(correct)
    if total_correct / len(scores) >= target:
        return float(np.count_nonzero(revised) / support)
    if not total_correct:
        return None

    # Precision bounds the size of any eligible prefix. Ties that would
    # extend a prefix beyond this bound cannot form a valid threshold.
    max_prefix = min(len(scores), int(np.ceil(total_correct / target)))
    cutoff_index = len(scores) - max_prefix
    cutoff = np.partition(scores, cutoff_index)[cutoff_index]
    keep = scores >= cutoff
    if np.count_nonzero(keep) > max_prefix:
        keep = scores > cutoff
    scores, correct, revised = scores[keep], correct[keep], revised[keep]
    if len(scores) == 0:
        return None
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    # Evaluate a single threshold for every group of tied scores.
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    true_positives = np.cumsum(correct[order])[ends]
    eligible = ends[true_positives / (ends + 1) >= target]
    if eligible.size == 0:
        return None
    return float(np.count_nonzero(revised[order[:eligible[-1] + 1]]) / support)


def _check_probs(scores):
    if np.any(~np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")


def _dense_probabilities(probs, docs, rel2id):
    if rel2id is None:
        raise ValueError("Dense probabilities require the relation ID mapping")
    pids = [pid for pid in sorted(rel2id, key=rel2id.get) if pid != "Na"]
    if getattr(probs, "ndim", None) == 2:
        offset = 0
        rows = []
        for doc in docs:
            entities = len(doc["vertexSet"])
            count = entities * (entities - 1)
            rows.append(probs[offset:offset + count])
            offset += count
        if offset != len(probs):
            raise ValueError("Probability rows must cover every canonical entity pair")
    else:
        rows = list(probs)
        if len(rows) != len(docs):
            raise ValueError("Expected one probability matrix per gold document")
    col_indexes = {pid: index for index, pid in enumerate(pids)}
    for doc, matrix in zip(docs, rows):
        pairs = canonical_pairs(len(doc["vertexSet"]))
        matrix = np.asarray(matrix)
        if matrix.shape == (len(pairs), len(pids) + 1):
            matrix = matrix[:, 1:]
        if matrix.shape != (len(pairs), len(pids)):
            raise ValueError(f"Probability shape differs from the candidate space for {doc['title']}")
        yield doc["title"], pairs, col_indexes, matrix


def _probability_metrics(probs, preds, docs, gold, additions, rel2id, target_prec):
    score_blocks, correct_blocks, revised_blocks = [], [], []
    squared_error = total = 0
    calibration_delta = np.zeros(ECE_BINS)
    if isinstance(probs, Mapping) or probs is None:
        scores_by_key = probs
        if scores_by_key is None:
            scores_by_key = {}
            for pred in preds:
                score = pred.get("score", pred.get("prob"))
                if score is not None:
                    key = _key(pred, pred["title"])
                    scores_by_key[key] = max(score, scores_by_key.get(key, score))
        _validate_keys(scores_by_key, _doc_index(docs))
        scores = np.array(list(scores_by_key.values()), dtype=float)
        _check_probs(scores)
        correct = np.array([key in gold for key in scores_by_key], dtype=bool)
        revised = np.array([key in additions for key in scores_by_key], dtype=bool)
        at_precision = _recall_at_precision(scores, correct, revised, len(additions), target_prec)
        return None, None, at_precision

    gold_by_title = {}
    for title, h, t, pid in gold:
        gold_by_title.setdefault(title, []).append((h, t, pid))
    for title, pairs, cols, matrix in _dense_probabilities(probs, docs, rel2id):
        pair_indexes = {pair: index for index, pair in enumerate(pairs)}
        labels = np.zeros(matrix.shape, dtype=bool)
        revised = np.zeros(matrix.shape, dtype=bool) if additions else None
        for h, t, pid in gold_by_title.get(title, ()):
            row, col = pair_indexes[h, t], cols[pid]
            labels[row, col] = True
            if revised is not None:
                revised[row, col] = (title, h, t, pid) in additions
        scores = matrix.ravel()
        target = labels.ravel()
        _check_probs(scores)
        residual = scores.astype(np.float64) - target
        squared_error += np.square(residual).sum()
        bins = np.minimum((scores.astype(np.float64) * ECE_BINS).astype(int), ECE_BINS - 1)
        calibration_delta += np.bincount(bins, weights=residual, minlength=ECE_BINS)
        total += scores.size
        if additions:
            score_blocks.append(scores)
            correct_blocks.append(target)
            revised_blocks.append(revised.ravel())

    at_precision = None
    if score_blocks:
        at_precision = _recall_at_precision(
            np.concatenate(score_blocks), np.concatenate(correct_blocks),
            np.concatenate(revised_blocks), len(additions), target_prec,
        )
    return (
        float(squared_error / total) if total else None,
        float(np.abs(calibration_delta).sum() / total) if total else None,
        at_precision,
    )


def evaluate_comprehensive(preds, gold_docs, orig_aligned_docs, train_facts_orig,
                           train_facts_distant, probs=None, target_prec=0.80, *,
                           rel2id=None, train_relation_freqs=None):
    """Evaluate on a fixed gold candidate space, returning rates in [0, 1].

    Pass the original triple frequency table from manifest.json for bottom-50
    ranking (including zero-frequency PIDs). Deduplicated mention facts cannot
    recover document-triple frequencies.

    For calibration, supply one dense matrix per gold document or a single
    row-concatenated matrix. Rows use canonical pairs and columns use positive
    relation IDs in order, with an optional leading Na column. A keyed
    (title, h, t, pid) score mapping or scores on predictions also supports
    the precision sweep over the supplied candidates.
    """
    if not 0 <= target_prec <= 1:
        raise ValueError("target_prec must be in [0, 1]")
    preds, docs = list(preds), list(gold_docs)
    by_title = _doc_index(docs)
    predicted, gold = _prediction_set(preds), _gold_set(docs)
    _validate_keys(predicted | gold, by_title)
    result = _official_counts(predicted, gold, docs, _fact_set(train_facts_orig),
                              _fact_set(train_facts_distant))

    sentence_ids = {
        doc["title"]: [sorted({mention["sent_id"] for mention in cluster})
                       for cluster in doc["vertexSet"]]
        for doc in docs
    }
    cooccurs = {}
    for title, h, t, _ in predicted | gold:
        pair = title, min(h, t), max(h, t)
        if pair not in cooccurs:
            cooccurs[pair] = min_sentence_distance(sentence_ids[title][h], sentence_ids[title][t]) == 0

    def intra(key):
        title, h, t, _ = key
        return cooccurs[title, min(h, t), max(h, t)]

    result["intra_f1"] = _slice_f1(predicted, gold, intra)
    result["inter_f1"] = _slice_f1(predicted, gold, lambda key: not intra(key))
    result["long_tail_official_f1"] = _slice_f1(
        predicted, gold,
        lambda key: key[3] not in HEAD_PIDS and (
            key[3] in rel2id and key[3] != "Na" if rel2id is not None
            else key[3].startswith("P") and key[3][1:].isdigit()
        ),
    )
    result["long_tail_bottom50_f1"] = None
    if train_relation_freqs is not None:
        universe = (set(rel2id) if rel2id is not None else set(train_relation_freqs)) - {"Na"}
        ordered = sorted(universe, key=lambda pid: (train_relation_freqs.get(pid, 0), pid))
        bottom = set(ordered[:len(ordered) // 2])
        result["long_tail_bottom50_f1"] = _slice_f1(predicted, gold, lambda key: key[3] in bottom)

    aligned = [doc for doc in (orig_aligned_docs or ()) if doc["title"] in by_title]
    aligned_titles = {doc["title"] for doc in aligned}
    original = _gold_set(aligned, "orig_labels")
    _validate_keys(original, by_title)
    additions = {key for key in gold if key[0] in aligned_titles} - original
    result["revised_only_recall"] = len(predicted & additions) / len(additions) if additions else None
    result["revised_only_doc_count"] = len(aligned_titles)
    result["revised_only_support"] = len(additions)
    result["brier"], result["ece"], result["revised_only_recall_at_p80"] = _probability_metrics(
        probs, preds, docs, gold, additions, rel2id, target_prec
    )
    return result


def paired_bootstrap(preds_a, preds_b, gold_docs, n_resamples=10000, seed=0):
    """Return micro-F1(A) minus micro-F1(B) and a paired 95% percentile interval."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    docs = list(gold_docs)
    index = _doc_index(docs)
    if not docs:
        raise ValueError("Bootstrap requires at least one gold document")
    predicted_a, predicted_b, gold = _prediction_set(preds_a), _prediction_set(preds_b), _gold_set(docs)
    _validate_keys(predicted_a | predicted_b | gold, index)
    counts = [Counter(key[0] for key in keys) for keys in
              (gold, predicted_a, predicted_a & gold, predicted_b, predicted_b & gold)]
    rows = np.array([[count[title] for count in counts] for title in index], dtype=np.int64)

    def delta(totals):
        g, p_a, tp_a, p_b, tp_b = totals.T
        return 2.0 * tp_a / np.maximum(g + p_a, 1) - 2.0 * tp_b / np.maximum(g + p_b, 1)

    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples)
    probabilities = np.full(len(docs), 1.0 / len(docs))
    chunk_size = max(1, 262144 // len(docs))
    for start in range(0, n_resamples, chunk_size):
        end = min(start + chunk_size, n_resamples)
        frequencies = rng.multinomial(len(docs), probabilities, size=end - start)
        samples[start:end] = delta(frequencies @ rows)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {"delta_f1": float(delta(rows.sum(axis=0))),
            "ci_low": float(lower), "ci_high": float(upper)}
