#!/usr/bin/env python3
"""Replay document audits on the paired training pool using NumPy on CPU."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

# Keep this standalone run from writing import caches into the training tree.
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.active_audit import build_active_audit_manifests, doremi_top_n


DRAWS = 1_000
SEED = 1337
BUDGETS = (("5%", 146), ("10%", 292))
METHODS = (
    "Uniform + HT",
    "Active Stratified (20/30/50) + Naive (unweighted)",
    "Active Stratified (20/30/50) + HT",
    "Active Stratified (20/30/50) + DR-HT",
    "DOREMI-style Deterministic Top-n",
)
TARGETS = (
    "omissions_total",
    "cross_sentence_omissions_total",
    "bottom_50_tail_omissions_total",
    "fixed_clean_brier_risk",
)


def triples(labels):
    return {(row["h"], row["t"], row["r"]) for row in labels}


def freeze_design(weak_docs, relations):
    """Accept only original-label views and freeze the score and covariates."""
    frequencies = Counter(r for doc in weak_docs for _, _, r in doc["original"])
    tail = set(sorted(relations, key=lambda r: (frequencies[r], r))[:len(relations) // 2])
    design, features, sentence_sets, pair_counts = [], [], [], []
    for doc in weak_docs:
        mentions = doc["sentences"]
        pairs = len(mentions) * (len(mentions) - 1)
        cross_pairs = 2 * sum(
            left.isdisjoint(right)
            for i, left in enumerate(mentions) for right in mentions[:i]
        )
        density = cross_pairs / pairs if pairs else 0.0
        weak = doc["original"]
        tail_pairs = len({(h, t) for h, t, r in weak if r in tail})
        score = density + tail_pairs
        design.append({"doc_id": doc["doc_id"], "fold": doc["fold"],
                       "active_score": score, "doremi_score": score})
        features.append((pairs, cross_pairs, density, len(weak), tail_pairs,
                         sum(mentions[h].isdisjoint(mentions[t]) for h, t, _ in weak)))
        sentence_sets.append(mentions)
        pair_counts.append(pairs)

    x = np.asarray(features, dtype=float)
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-12)
    x = np.column_stack((np.ones(len(x)), x))
    pair_counts = np.asarray(pair_counts)
    probabilities = {
        r: (frequencies[r] + 0.5) / (pair_counts.sum() + 1) for r in relations
    }
    return design, x, tail, sentence_sets, pair_counts, probabilities


def score_outcomes(documents, weak_docs, tail, sentence_sets, pair_counts, probabilities):
    """Build finite-population targets after the audit scores have been frozen."""
    outcomes = []
    negative_brier_sum = math.fsum(p * p for p in probabilities.values())
    for doc, weak, mentions, pairs in zip(documents, weak_docs, sentence_sets, pair_counts):
        revised = triples(doc["rev_labels"])
        omitted = revised - weak["original"]
        brier = negative_brier_sum * pairs + math.fsum(1 - 2 * probabilities[r] for _, _, r in revised)
        outcomes.append((
            len(omitted),
            sum(mentions[h].isdisjoint(mentions[t]) for h, t, _ in omitted),
            sum(r in tail for _, _, r in omitted),
            brier / (pairs * len(probabilities)) if pairs else 0.0,
        ))
    return np.asarray(outcomes)


def stratified_variance(values, samples):
    """Estimate total variance under independent within-stratum SRSWOR."""
    variance = np.zeros(values.shape[1])
    for rows, population_size in samples:
        n = len(rows)
        if n < population_size:
            variance += population_size**2 * (1 - n / population_size) * values[rows].var(
                axis=0, ddof=1
            ) / n
    return variance


def cross_fitted_control(x, folds, selected, weights, observed):
    """Predict each fold with a design-weighted ridge fit on other-fold audits."""
    control = np.empty((len(x), observed.shape[1]))
    penalty = np.eye(x.shape[1]) * 0.01
    penalty[0, 0] = 0.0
    for fold in np.unique(folds):
        target = folds == fold
        source = ~target[selected]
        x_source = x[selected[source]]
        w = weights[source] / weights[source].sum()
        weighted_x = x_source.T * w
        beta = np.linalg.solve(weighted_x @ x_source + penalty, weighted_x @ observed[source])
        control[target] = np.maximum(0.0, x[target] @ beta)
    return control


def summarize(estimates, truth, design_bias, coverage):
    error = estimates - truth
    sd = float(estimates.std(ddof=1))
    return {
        "truth": float(truth),
        "mean": float(estimates.mean()),
        "bias": float(error.mean()),
        "design_bias": float(design_bias),
        "relative_bias_pct": float(100 * error.mean() / truth),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "sd": sd,
        "mc_se": sd / np.sqrt(len(estimates)),
        "coverage_95": float(np.mean(coverage)) if coverage is not None else None,
        "replicates": len(estimates),
    }


def simulate(design, x, outcomes):
    ids = np.array([doc["doc_id"] for doc in design])
    folds = np.array([doc["fold"] for doc in design])
    indices = {doc_id: i for i, doc_id in enumerate(ids)}
    size = len(ids)
    scale = np.array([1, 1, 1, size])
    truth = outcomes.sum(axis=0) / scale
    estimates = np.empty((len(BUDGETS), len(METHODS), DRAWS, len(TARGETS)))
    coverage = np.zeros_like(estimates, dtype=bool)
    interval_methods = (0, 2, 3)
    diagnostics = {}

    for budget_index, (budget, n) in enumerate(BUDGETS):
        top = doremi_top_n(design, n)
        top_rows = [indices[doc_id] for doc_id in top["doc_ids"]]
        estimates[budget_index, 4] = size * outcomes[top_rows].mean(axis=0) / scale
        diagnostics[budget] = {
            "audit_docs": n,
            "uniform": {"pi": n / size, "max_weight": size / n, "ess": n},
            "deterministic": {"selected_doc_ids": top["doc_ids"], "pi_selected": 1,
                              "pi_elsewhere": 0, "zero_inclusion_docs": size - n},
            "audit_draws": [],
        }

    for draw, streams in enumerate(np.random.SeedSequence(SEED).spawn(DRAWS)):
        active, uniform = streams.spawn(2)
        active_seed = int(active.generate_state(1, dtype=np.uint64)[0])
        entries = build_active_audit_manifests(
            design, budgets=tuple(n for _, n in BUDGETS), seeds=(active_seed,)
        )["seeds"][str(active_seed)]
        uniform_order = np.random.default_rng(uniform).permutation(size)
        for budget_index, (budget, n) in enumerate(BUDGETS):
            entry = entries[str(n)]
            uniform_rows = uniform_order[:n]
            selected = np.array([indices[d] for d in entry["doc_ids"]])
            weights = np.array([entry["w_d"][d] for d in entry["doc_ids"]])
            cells = [cell for fold in entry["folds"] for cell in fold["strata"]]
            samples = [(np.array([indices[d] for d in cell["doc_ids"]]), cell["N_s"])
                       for cell in cells]

            observed = outcomes[selected]
            control = cross_fitted_control(x, folds, selected, weights, observed)
            residuals = np.zeros_like(outcomes)
            residuals[selected] = observed - control[selected]
            values = (
                size * outcomes[uniform_rows].mean(axis=0),
                size * observed.mean(axis=0),
                weights @ observed,
                control.sum(axis=0) + weights @ residuals[selected],
            )
            estimates[budget_index, :4, draw] = np.asarray(values) / scale

            variances = (
                stratified_variance(outcomes, [(uniform_rows, size)]),
                stratified_variance(outcomes, samples),
                stratified_variance(residuals, samples),
            )
            for method_index, variance in zip(interval_methods, variances):
                error = estimates[budget_index, method_index, draw] - truth
                coverage[budget_index, method_index, draw] = abs(error) <= 1.96 * np.sqrt(variance) / scale

            record = diagnostics[budget]
            if draw == 0:
                pi = np.array([entry["pi_d"][d] for d in ids])
                if not (np.all(pi > 0) and np.isclose(pi.sum(), n)):
                    raise ValueError("Active inclusion probabilities must be positive and sum to budget")
                record["active"] = {
                    "zero_inclusion_docs": 0,
                    "max_weight": float(weights.max()),
                    "ess": float(weights.sum()**2 / (weights @ weights)),
                    "fold_strata": [
                        {"fold": fold["fold"], **{k: v for k, v in cell.items() if k != "doc_ids"}}
                        for fold in entry["folds"] for cell in fold["strata"]
                    ],
                }
                record["naive_design_bias"] = (size / n * (pi @ outcomes) / scale - truth).tolist()
            record["audit_draws"].append({
                "active_seed": str(active_seed),
                "active_doc_ids": entry["doc_ids"],
                "uniform_doc_ids": ids[uniform_rows].tolist(),
            })

    for budget_index, (budget, _) in enumerate(BUDGETS):
        record = diagnostics[budget]
        exact_bias = np.zeros((len(METHODS), len(TARGETS)))
        exact_bias[1] = record.pop("naive_design_bias")
        exact_bias[4] = estimates[budget_index, 4, 0] - truth
        record["metrics"] = {
            name: {
                method: summarize(
                    estimates[budget_index, i, :, j], truth[j], exact_bias[i, j],
                    coverage[budget_index, i, :, j] if i in interval_methods else None,
                )
                for i, method in enumerate(METHODS)
            }
            for j, name in enumerate(TARGETS)
        }
    return diagnostics


def write_summary(results, path):
    output = [
        "# Active audit Monte Carlo simulation",
        "",
        f"Each budget uses {results['replicates']:,} draws from the "
        f"{results['population_docs']:,}-document paired training pool.",
        "The ranking adds the fraction of ordered entity pairs with no shared mention sentence "
        "to the number of distinct ordered pairs with an original bottom-half relation. "
        "Both ranked designs use this same frozen proxy. The deterministic row adapts DOREMI's "
        "top-n selection rule to documents using the proxy score.",
        "Cross-sentence and tail omission counts can overlap. The risk target is the mean "
        "document Brier loss against revised labels for a fixed predictor based on original "
        "relation frequencies per candidate pair.",
        "",
        "Uniform HT uses simple random sampling without replacement. Active HT uses the exact "
        "fold-stratum inclusion probabilities. DR-HT adds the full-pool control total and "
        "applies HT to the audited residuals. Each fold's ridge control uses only other-fold "
        "audits. Conditional on those audits, the target fold retains its original inclusion "
        "probabilities, which gives design bias zero for each reported estimand. DR-HT coverage "
        "uses an approximate plug-in interval because the fitted fold controls can induce "
        "dependence across residual totals. The deterministic estimate extrapolates its "
        "selected-sample mean to the corpus.",
    ]
    labels = ("All omissions", "Cross-sentence omissions", "Bottom-half tail omissions",
              "Fixed clean Brier risk")
    for budget, record in results["budgets"].items():
        active = record["active"]
        omissions = record["metrics"][TARGETS[0]]
        tail = record["metrics"][TARGETS[2]]
        naive_bias = omissions[METHODS[1]]["design_bias"] / omissions[METHODS[1]]["truth"]
        top_bias = omissions[METHODS[4]]["design_bias"] / omissions[METHODS[4]]["truth"]
        tail_bias = tail[METHODS[1]]["design_bias"] / tail[METHODS[1]]["truth"]
        rmse_change = omissions[METHODS[3]]["rmse"] / omissions[METHODS[2]]["rmse"] - 1
        tail_rmse_change = tail[METHODS[3]]["rmse"] / tail[METHODS[2]]["rmse"] - 1
        output += [
            "", f"## {budget} budget ({record['audit_docs']} documents)", "",
            f"Exact bias for total omissions is {naive_bias:+.2%} for active Naive and "
            f"{top_bias:+.2%} for deterministic top-n. Active Naive has {tail_bias:+.2%} "
            "exact bias on bottom-half tail omissions. Relative to active HT, DR-HT changes "
            f"RMSE by {rmse_change:+.2%} for total omissions and {tail_rmse_change:+.2%} "
            "for tail omissions.",
            "",
            f"Active Kish ESS is {active['ess']:.1f} and the maximum weight is "
            f"{active['max_weight']:.2f}. Deterministic top-n assigns zero inclusion "
            f"probability to {record['deterministic']['zero_inclusion_docs']:,} documents.",
        ]
        for target, label in zip(TARGETS, labels):
            rows = record["metrics"][target]
            precision = ".7f" if target == "fixed_clean_brier_risk" else ",.1f"
            truth = rows[METHODS[0]]["truth"]
            output += [
                "", f"### {label}", "", f"Corpus truth is **{truth:{precision}}**.", "",
                "| Method | Mean | MC bias | Exact bias | MC SE | RMSE | 95% coverage |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for method, row in rows.items():
                coverage = row["coverage_95"]
                interval = f"{coverage:.1%}" if coverage is not None else "—"
                numbers = [format(row[k], precision) for k in
                           ("mean", "bias", "design_bias", "mc_se", "rmse")]
                output.append("| " + " | ".join([method, *numbers, interval]) + " |")
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def main():
    processed = ROOT / "data" / "processed"
    source = processed / "paired_train.json"
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    if digest != manifest["processed_sha256"][source.name]:
        raise ValueError("Paired training data do not match the processed manifest")
    documents = sorted(json.loads(raw), key=lambda doc: doc["doc_id"])
    if len(documents) != 2_924:
        raise ValueError("Expected the 2,924-document strictly paired training pool")
    relations = set(json.loads((processed / "rel2id.json").read_text(encoding="utf-8"))) - {"Na"}
    weak_docs = [
        {"doc_id": doc["doc_id"], "fold": doc["fold"], "original": triples(doc["orig_labels"]),
         "sentences": [{m["sent_id"] for m in cluster} for cluster in doc["vertexSet"]]}
        for doc in documents
    ]
    design, x, tail, sentences, pair_counts, probabilities = freeze_design(weak_docs, relations)
    outcomes = score_outcomes(documents, weak_docs, tail, sentences, pair_counts, probabilities)
    budgets = simulate(design, x, outcomes)
    results = {
        "input": str(source.relative_to(ROOT)),
        "sha256": digest,
        "population_docs": len(documents),
        "replicates": DRAWS,
        "master_seed": SEED,
        "numpy_version": np.__version__,
        "score": "cross-sentence pair density + original bottom-50%-relation pair count",
        "tail_relation_ids": sorted(tail),
        "budgets": budgets,
    }

    output = ROOT / "runs" / "active_audit_mc_sim"
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    write_summary(results, output / "summary.md")
    print(f"Completed {DRAWS:,} draws per budget. Results saved in {output.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
