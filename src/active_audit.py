"""Fixed-score document auditing and finite-population HT verification."""

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping
from decimal import Decimal
from numbers import Integral

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


STRATA = ("low", "mid", "high")
QUOTA = (2, 3, 5)
DEFAULT_SEEDS = (1337, 2027, 3407, 4517, 5627)


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().double().numpy()
    return np.asarray(value, dtype=np.float64)


def _top_mean(values, k, empty=0.0):
    k = min(k, len(values))
    return float(np.partition(values, len(values) - k)[-k:].mean()) if k else empty


def score_document(teacher_logits, pair_meta, orig_labels, rel_freqs, *,
                   top_k=10, cross_weight=1.0, tail_weight=1.0):
    """Score one document using [teachers, pairs, TH + relations] OOF logits.

    Active ranks weak-unlabeled triples by the equal-weight mean of near-TH
    uncertainty and hard-vote disagreement. Multipliers use cross-sentence
    status and reverse frequency percentile (average ranks for ties).
    DOREMI uses Eq. 2 per relation and Eq. 4 (sum of log disagreement) per pair.
    Both document scores average the top k of their respective candidate units.
    """
    logits = _array(teacher_logits)
    if (logits.ndim != 3 or logits.shape[0] < 2 or logits.shape[2] < 2
            or not np.isfinite(logits).all() or top_k < 1):
        raise ValueError("provide at least two finite OOF teacher matrices and positive top_k")
    obs = _array(orig_labels)
    freqs = _array(rel_freqs)
    n_pairs, n_labels = logits.shape[1:]
    if obs.shape == (n_pairs, n_labels):
        obs = obs[:, 1:]
    if freqs.shape == (n_labels,):
        freqs = freqs[1:]
    if (obs.shape != (n_pairs, n_labels - 1) or freqs.shape != (n_labels - 1,)
            or not np.isin(obs, (0, 1)).all() or not np.isfinite(freqs).all()
            or (freqs < 0).any()):
        raise ValueError("weak labels and nonnegative frequencies must align with logits")
    if any(not math.isfinite(w) or w < 0 for w in (cross_weight, tail_weight)):
        raise ValueError("score multipliers must be finite and nonnegative")
    distances = _array(pair_meta["min_sent_dist"] if isinstance(pair_meta, Mapping)
                       else [row["min_sent_dist"] for row in pair_meta])
    if distances.shape != (n_pairs,):
        raise ValueError("pair metadata must align with candidate pairs")

    margins = logits[:, :, 1:] - logits[:, :, :1]
    p = expit(margins)
    uncertainty = 1 - 2 * np.abs(p.mean(0) - 0.5)
    voted_positive = (margins > 0).sum(0)
    teachers = len(logits)
    disagreement = 2 * voted_positive * (teachers - voted_positive) / (teachers * (teachers - 1))
    rarity = (len(freqs) - rankdata(freqs)) / max(1, len(freqs) - 1)
    active = 0.5 * (uncertainty + disagreement)
    active *= (1 + cross_weight * (distances > 0))[:, None] * (1 + tail_weight * rarity)

    relation_disagreement = (1 - p.prod(0) - (1 - p).prod(0)).clip(0, 1)
    floor = 1e-12
    pair_scores = np.log(relation_disagreement.clip(min=floor)).sum(1)
    return {
        "active_score": _top_mean(active[obs == 0], top_k),
        "doremi_score": _top_mean(pair_scores, top_k, (n_labels - 1) * math.log(floor)),
    }


def score_documents(documents, oof_teacher_logits, rel_freqs, **score_options):
    """Score contract records by doc_id using only OOF logits and weak fields."""
    return [
        {"doc_id": int(doc["doc_id"]), "fold": int(doc["fold"]),
         **score_document(oof_teacher_logits[doc["doc_id"]], doc["pair_meta"],
                          doc["orig_labels"], rel_freqs, **score_options)}
        for doc in documents
    ]


def _tie(doc_id):
    return hashlib.sha256(str(doc_id).encode()).digest(), doc_id


def _population(scored_docs):
    population = {}
    for doc in scored_docs:
        doc_id = int(doc["doc_id"])
        if (doc_id in population or not math.isfinite(doc["active_score"])
                or not math.isfinite(doc["doremi_score"])):
            raise ValueError("document IDs must be unique and scores finite")
        population[doc_id] = doc
    if not population:
        raise ValueError("the audit pool must contain at least one document")
    return population


def _stratify(population):
    by_fold = defaultdict(list)
    for doc_id, doc in population.items():
        by_fold[int(doc["fold"])].append(doc_id)
    strata = {}
    for fold, ids in sorted(by_fold.items()):
        ranked = sorted(ids, key=lambda d: (population[d]["active_score"], _tie(d)))
        for level, group in enumerate(np.array_split(ranked, len(STRATA))):
            if len(group):
                strata[fold, level] = group.tolist()
    return strata


def _quota_snapshots(strata, sizes):
    """Reserve a slot per stratum then allocate each remaining slot once."""
    counts = dict.fromkeys(strata, 1)
    capacities = {key: len(ids) for key, ids in strata.items()}
    by_fold = defaultdict(list)
    for key in strata:
        by_fold[key[0]].append(key)
    fold_counts = {fold: len(keys) for fold, keys in by_fold.items()}
    snapshots = {}
    current = len(strata)
    for size in sorted(set(sizes)):
        if not len(strata) <= size <= sum(capacities.values()):
            raise ValueError("budget must cover every nonempty fold/stratum and fit the pool")
        while current < size:
            eligible = [key for key in strata if counts[key] < capacities[key]]
            fold = min((key[0] for key in eligible), key=lambda k: (fold_counts[k], k))
            next_fold_count = fold_counts[fold] + 1
            key = max((key for key in eligible if key[0] == fold),
                      key=lambda key: (QUOTA[key[1]] * next_fold_count - 10 * counts[key],
                                       key[1]))
            counts[key] += 1
            fold_counts[fold] = next_fold_count
            current += 1
        snapshots[size] = counts.copy()
    return snapshots


def _permutations(strata, seed):
    # One independent stream per fold-stratum; prefixes couple nested budgets.
    children = np.random.SeedSequence(seed).spawn(len(strata))
    return {key: np.random.default_rng(child).permutation(ids).tolist()
            for (key, ids), child in zip(strata.items(), children)}


def _doremi_top_n(population, size):
    return sorted(population, key=lambda d: (-population[d]["doremi_score"], _tie(d)))[:size]


def doremi_top_n(scored_docs, n):
    """Return deterministic DOREMI-style top-n doc IDs and population pi=0/1."""
    population = _population(scored_docs)
    if not isinstance(n, Integral) or not 0 <= n <= len(population):
        raise ValueError("n must be an integer within the audit population")
    chosen = _doremi_top_n(population, n)
    selected = set(chosen)
    return {"doc_ids": chosen, "pi_d": {d: float(d in selected) for d in population}}


def build_active_audit_manifests(scored_docs, budgets=(0.01, 0.02, 0.05, 0.10, 0.20),
                                 *, seeds=DEFAULT_SEEDS, paid_dev_ids=()):
    """Build one track in the contract's seed/budget layout, with fold strata.

    Integer budgets are total paid document counts. Fractional budgets use
    floor(fraction * full population). Paid dev IDs are excluded before
    stratification and charged to the same total. As in the contract, paid
    dev fractional budgets below 5% are unavailable. Budgets without enough
    slots for positive pi in each nonempty stratum raise ValueError.
    """
    original = _population(scored_docs)
    paid_dev = set(paid_dev_ids)
    if not paid_dev <= original.keys():
        raise ValueError("paid dev IDs must belong to the scored population")
    population = {doc_id: doc for doc_id, doc in original.items() if doc_id not in paid_dev}
    if not population:
        raise ValueError("no documents remain for audit training")
    strata = _stratify(population)
    sizes = {}
    for budget in budgets:
        fraction = Decimal(str(budget))
        if isinstance(budget, Integral):
            total, available = int(budget), True
            budget_key = str(budget)
        else:
            if not fraction.is_finite() or not 0 < fraction <= 1:
                raise ValueError("fractional budgets must be in (0, 1]")
            total = int(len(original) * fraction)
            available = not paid_dev or fraction >= Decimal("0.05")
            budget_key = format(fraction, ".2f") if fraction == round(fraction, 2) else str(fraction)
        sizes[budget_key] = (total, total - len(paid_dev) if available else 0, available)
    plans = _quota_snapshots(strata, [n for _, n, available in sizes.values() if available])
    runs = {}
    for seed in seeds:
        permutations = _permutations(strata, seed)
        entries = {}
        for budget, (total, n, available) in sizes.items():
            plan = plans[n] if available else dict.fromkeys(strata, 0)
            folds = defaultdict(list)
            pi, weights, sampled = {}, {}, []
            for key, ids in strata.items():
                fold, level = key
                n_s, N_s = plan[key], len(ids)
                chosen = permutations[key][:n_s]
                probability = n_s / N_s
                weight = 1 / probability if probability else None
                folds[fold].append({"stratum": STRATA[level], "N_s": N_s, "n_s": n_s,
                                    "pi_d": probability, "w_d": weight, "doc_ids": chosen})
                pi.update(dict.fromkeys(ids, probability))
                weights.update(dict.fromkeys(ids, weight))
                sampled.extend(chosen)
            entries[budget] = {
                "seed": int(seed), "available": available, "n_total": total, "n_train": n,
                "doc_ids": sorted(sampled), "pi_d": pi, "w_d": weights,
                "folds": [{"fold": fold, "N_k": sum(row["N_s"] for row in cells),
                           "n_k": sum(row["n_s"] for row in cells), "strata": cells}
                          for fold, cells in folds.items()],
                "doremi": doremi_top_n(population.values(), n),
            }
        runs[str(seed)] = entries
    return {"paid_dev_ids": sorted(paid_dev), "train_pool_ids": sorted(population), "seeds": runs}


def verify_ht_selection_bias(scored_docs, truth_by_doc, control_by_doc, n_audit, *,
                             draws=1000, seed=1337, target="mean",
                             denominator_by_doc=None, denominator_control_by_doc=None):
    """Compare equal-cost designs on fixed per-document values over MC draws.

    Truth is for the isolated scorer. Controls must be frozen before sampling.
    Targets are population means or totals, or ratios of separately estimated
    totals when a denominator is supplied. A ratio of HT totals can be biased.
    Coverage uses normal intervals with stratified finite-population variance
    for HT/DR and delta-method linearization for ratios. Coverage is undefined
    if any noncensus stratum has only one sampled unit.
    """
    population = _population(scored_docs)
    strata = _stratify(population)
    plan = _quota_snapshots(strata, [n_audit])[n_audit]
    if not isinstance(draws, Integral) or draws < 2 or target not in {"mean", "total"}:
        raise ValueError("use at least two draws and a mean or total target")
    ids = sorted(population)

    def aligned(values):
        if values.keys() != population.keys():
            raise ValueError("values must cover exactly the audit population")
        result = np.array([values[doc_id] for doc_id in ids], dtype=np.float64)
        if result.shape != (len(ids),) or not np.isfinite(result).all():
            raise ValueError("each population member needs one finite value")
        return result

    truth = aligned(truth_by_doc)[:, None]
    control = aligned(control_by_doc)[:, None]
    ratio = denominator_by_doc is not None
    if ratio:
        denominator = aligned(denominator_by_doc)
        if (denominator < 0).any() or not denominator.sum() > 0:
            raise ValueError("ratio denominators must be nonnegative with a positive total")
        predicted = (np.zeros(len(ids)) if denominator_control_by_doc is None
                     else aligned(denominator_control_by_doc))
        truth = np.column_stack((truth, denominator))
        control = np.column_stack((control, predicted))
    elif denominator_control_by_doc is not None:
        raise ValueError("a denominator control requires a truth denominator")

    divisor = len(ids) if target == "mean" else 1

    def estimand(totals):
        if ratio:
            return float(totals[0] / totals[1]) if totals[1] > 0 else np.nan
        return float(totals[0] / divisor)

    index = {doc_id: i for i, doc_id in enumerate(ids)}
    cells = [(np.array([index[d] for d in members]), plan[key]) for key, members in strata.items()]
    valid_variance = all(n >= 2 or n == len(members) for members, n in cells)
    true_value = estimand(truth.sum(0))
    residual = truth - control
    control_total = control.sum(0)
    rng = np.random.default_rng(seed)
    naive, ht, dr = np.full((3, draws), np.nan)
    ht_cover, dr_cover = [], []
    for draw in range(draws):
        samples = [rng.choice(members, n, replace=False) for members, n in cells]
        naive[draw] = estimand(truth[np.concatenate(samples)].sum(0) * (len(ids) / n_audit))
        for outcome, base, estimates, coverage in (
            (truth, np.zeros(truth.shape[1]), ht, ht_cover),
            (residual, control_total, dr, dr_cover),
        ):
            total = base.copy()
            for (members, _), sampled in zip(cells, samples):
                total += len(members) * outcome[sampled].mean(0)
            value = estimand(total)
            estimates[draw] = value
            if valid_variance and np.isfinite(value):
                variance = 0.0
                for (members, n), sampled in zip(cells, samples):
                    if n == len(members):
                        continue
                    values = outcome[sampled, 0]
                    if ratio:
                        values = (values - value * outcome[sampled, 1]) / total[1]
                    else:
                        values = values / divisor
                    variance += len(members) ** 2 * (1 - n / len(members)) * values.var(ddof=1) / n
                coverage.append(abs(value - true_value) <= 1.96 * math.sqrt(variance) + 1e-12)

    def summary(estimates, coverage=()):
        valid = estimates[np.isfinite(estimates)]
        error = valid - true_value
        return {"mean": float(valid.mean()) if len(valid) else None,
                "bias": float(error.mean()) if len(valid) else None,
                "rmse": float(np.sqrt(np.mean(error ** 2))) if len(valid) else None,
                "mc_se": float(valid.std(ddof=1) / math.sqrt(len(valid))) if len(valid) > 1 else None,
                "valid_draws": len(valid),
                "coverage_95": float(np.mean(coverage)) if len(coverage) else None}

    top_n = _doremi_top_n(population, n_audit)
    top_total = truth[[index[d] for d in top_n]].sum(0) * (len(ids) / n_audit)
    weights = np.concatenate([np.full(n, len(members) / n) for members, n in cells])
    return {
        "truth": true_value, "draws": int(draws), "seed": int(seed),
        "naive": summary(naive),
        "active_ht": summary(ht, ht_cover),
        "dr_active_ht": summary(dr, dr_cover),
        "doremi_top_n": {**summary(np.full(draws, estimand(top_total))),
                         "zero_inclusion_count": len(ids) - n_audit},
        "active_zero_inclusion_count": 0,
        "effective_sample_size": float(weights.sum() ** 2 / (weights ** 2).sum()),
        "max_weight": float(weights.max()),
        "strata": [{"fold": fold, "stratum": STRATA[level], "N_s": len(strata[fold, level]),
                    "n_s": n, "pi_d": n / len(strata[fold, level])}
                   for (fold, level), n in plan.items()],
    }
