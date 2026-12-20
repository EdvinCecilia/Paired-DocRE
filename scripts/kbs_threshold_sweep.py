"""Exact, CPU-only resampling of the major-revision development thresholds."""

import numpy as np


def _by_doc(values, doc, n_docs):
    ends = np.bincount(doc, minlength=n_docs).cumsum()
    return np.split(values[np.argsort(doc, kind="stable")], ends[:-1])


def _best(indices, objective, precision, delta):
    """Use the same lexicographic order as operating_points, including zero."""
    for values in (objective, precision):
        selected = values[indices]
        indices = indices[selected == selected.max()]
        if len(indices) == 1:
            return delta[indices[0]]
    tied = delta[indices]
    distance = np.abs(tied)
    return tied[distance == distance.min()].max()


def select_offsets(scores, correct, doc, gold, samples, floors):
    """Select F1 and precision-constrained recall offsets for document draws.

    The first three arrays contain one entry per top-four candidate. Each row
    of samples indexes gold and may repeat documents. Each floor applies only
    to its row. Both returned arrays are float64, with NaN for infeasible floors.

    After the first true positive, extending a prefix by a tie group containing
    only false positives lowers both F1 and precision at unchanged recall. Thus
    it suffices to score ties with a true positive in the draw, plus the explicit
    zero offset. Draws without true positives are handled separately below.
    """
    scores = np.asarray(scores)
    if scores.dtype.kind != "f":
        scores = scores.astype(np.float64)
    correct = np.asarray(correct, dtype=bool)
    doc = np.asarray(doc, dtype=np.intp)
    gold = np.asarray(gold, dtype=np.int64)
    samples = np.asarray(samples, dtype=np.intp)
    floors = np.asarray(floors, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != correct.shape or scores.shape != doc.shape:
        raise ValueError("Expected aligned one-dimensional candidate arrays")
    if gold.ndim != 1 or samples.ndim != 2 or floors.shape != (len(samples),):
        raise ValueError("Expected per-document gold counts, sample rows and one floor per row")
    n_docs = len(gold)
    if any(np.any((ids < 0) | (ids >= n_docs)) for ids in (doc, samples)):
        raise ValueError("Document index outside the gold array")
    if not np.isfinite(scores).all():
        raise ValueError("Expected finite candidate margins")

    result = {"f1": np.zeros(len(samples)), "floor": np.full(len(samples), np.nan)}
    if not samples.size or not scores.size:
        return result

    # Bin each prediction at the first descending true-positive score it meets.
    # This includes *all* candidates tied at that score. The last (overflow)
    # bin cannot affect any of these thresholds. Compute nextafter in float64.
    boundaries = np.unique(-scores[correct])
    bins = np.searchsorted(boundaries, -scores, side="left")
    offsets = np.nextafter(-boundaries.astype(np.float64), -np.inf)
    # Cache per-document prefix counts when this takes no more entries than
    # retaining one bin per candidate. Otherwise build the same counts per draw.
    width = len(boundaries) + 1
    cache_counts = n_docs * width <= len(scores)
    if cache_counts:
        counts = np.bincount(doc * width + bins, minlength=n_docs * width)
        prefixes = counts.reshape(n_docs, width)
        prefixes.cumsum(axis=1, out=prefixes)
    else:
        all_bins = _by_doc(bins, doc, n_docs)
    hit_bins = _by_doc(bins[correct], doc[correct], n_docs)
    highest = np.full(n_docs, -np.inf)
    np.maximum.at(highest, doc, scores)
    signed_zero = np.signbit(scores[scores == 0]).any()
    if signed_zero:
        raw_scores = _by_doc(scores, doc, n_docs)
    natural_count = np.bincount(doc[scores > 0], minlength=n_docs)
    natural_tp = np.bincount(doc[correct & (scores > 0)], minlength=n_docs)

    for i, row in enumerate(samples):
        hits = np.concatenate([hit_bins[d] for d in row])
        if not hits.size:
            # F1 is always zero. For a nonempty eligible prediction set choose
            # the offset closest to zero, including a tie at a zero margin.
            top = highest[row].max()
            if top == 0 and signed_zero:
                # The original sweep considers the top margin before delta=0.
                # Preserve its sign even when +0 and -0 tie in argsort.
                selected = np.concatenate([raw_scores[d] for d in row])
                result["f1"][i] = selected[np.argsort(selected)[-1]]
            if floors[i] <= 0 and np.isfinite(top):
                result["floor"][i] = 0. if top > 0 else np.nextafter(top, -np.inf)
            continue

        frequencies = np.bincount(hits)
        active = np.flatnonzero(frequencies)
        if cache_counts:
            predicted = np.zeros(width, dtype=np.int64)
            for d in row:
                predicted += prefixes[d]
        else:
            predicted = np.bincount(np.concatenate([all_bins[d] for d in row])).cumsum()
        count = np.append(predicted[active], natural_count[row].sum())
        tp = np.append(frequencies[active].cumsum(), natural_tp[row].sum())
        delta = np.append(offsets[active], 0.)
        total = gold[row].sum()
        precision = tp / np.maximum(count, 1)
        f1 = 2.0 * tp / np.maximum(total + count, 1)
        result["f1"][i] = _best(np.arange(len(delta)), f1, precision, delta)
        eligible = np.flatnonzero((count > 0) & (precision >= floors[i]))
        if eligible.size:
            recall = tp / max(total, 1)
            result["floor"][i] = _best(eligible, recall, precision, delta)
    return result
