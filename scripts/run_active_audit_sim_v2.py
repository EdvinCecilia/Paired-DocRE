#!/usr/bin/env python3
"""Replay the CPU audit simulation and diagnose cross-fitted fold covariance."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import run_active_audit_sim as original
from src.active_audit import _permutations, _stratify


UNIFORM_DR = "Uniform + DR-HT"
ACTIVE_DR = original.METHODS[3]
OUTPUT = original.ROOT / "runs" / "active_audit_mc_sim_v2"


def fold_contributions(control, residuals, selected, weights, fold_rows, scale):
    """Each fold contributes its control total and weighted audit residuals."""
    contributions = []
    for members in fold_rows:
        in_fold = np.isin(selected, members)
        contributions.append(
            (control[members].sum(axis=0) + weights[in_fold] @ residuals[selected[in_fold]])
            / scale
        )
    return np.asarray(contributions)


def covariance_diagnostic(contributions, plugin):
    """Decompose the empirical sample variance using the full fold covariance."""
    covariance = np.cov(contributions, rowvar=False, ddof=1)
    full = float(contributions.sum(axis=1).var(ddof=1))
    marginal = float(np.trace(covariance))
    between = float(2 * np.triu(covariance, k=1).sum())
    np.testing.assert_allclose(full, marginal + between, rtol=1e-12, atol=0)
    mean_plugin = float(plugin.mean())
    return {
        "var_full": full,
        "sum_fold_variances": marginal,
        "twice_sum_between_fold_covariances": between,
        "between_fold_covariance_pct": 100 * between / full,
        "mean_var_plugin": mean_plugin,
        "mean_var_plugin_over_var_full": mean_plugin / full,
        "fold_covariance_matrix": covariance.tolist(),
    }


def add_diagnostics(budgets, design, x, outcomes):
    ids = np.asarray([doc["doc_id"] for doc in design])
    folds = np.asarray([doc["fold"] for doc in design])
    indices = {doc_id: i for i, doc_id in enumerate(ids)}
    fold_ids = np.unique(folds)
    fold_rows = [np.flatnonzero(folds == fold) for fold in fold_ids]
    scale = np.array([1, 1, 1, len(ids)])
    truth = outcomes.sum(axis=0) / scale
    strata = _stratify({doc["doc_id"]: doc for doc in design})
    # Leave the original active and corpus-wide uniform streams in slots 0 and 1.
    # Use independent fold permutations in slot 2, with nested budget prefixes.
    uniform_orders = [
        [np.random.default_rng(child).permutation(members)
         for child, members in zip(stream.spawn(3)[2].spawn(len(fold_ids)), fold_rows)]
        for stream in np.random.SeedSequence(original.SEED).spawn(original.DRAWS)
    ]

    for record in budgets.values():
        active_cells = record["active"]["fold_strata"]
        fold_sizes = [sum(cell["n_s"] for cell in active_cells if cell["fold"] == fold)
                      for fold in fold_ids]
        uniform_pi = np.array([n / len(rows) for n, rows in zip(fold_sizes, fold_rows)])
        uniform_weights = np.repeat(1 / uniform_pi, fold_sizes)
        record["uniform_dr_design"] = {
            "folds": [
                {"fold": int(fold), "N_k": len(rows), "n_k": n, "pi_d": float(pi)}
                for fold, rows, n, pi in zip(fold_ids, fold_rows, fold_sizes, uniform_pi)
            ],
            "seed_sequence_child": 2,
        }
        active_weights_by_id = {
            doc_id: cell["w_d"]
            for members, cell in zip(strata.values(), active_cells)
            for doc_id in members
        }
        shape = (original.DRAWS, len(original.TARGETS))
        fold_estimates = {
            method: np.empty((shape[0], len(fold_ids), shape[1]))
            for method in (UNIFORM_DR, ACTIVE_DR)
        }
        plugin = {method: np.empty(shape) for method in fold_estimates}
        uniform_ht = np.empty(shape)
        uniform_ht_plugin = np.empty(shape)

        for draw, entry in enumerate(record["audit_draws"]):
            sampled_folds = [order[:n] for order, n in zip(uniform_orders[draw], fold_sizes)]
            uniform_selected = np.concatenate(sampled_folds)
            uniform_samples = [(rows, len(members))
                               for rows, members in zip(sampled_folds, fold_rows)]
            active_selected = np.array([indices[d] for d in entry["active_doc_ids"]])
            active_weights = np.array([active_weights_by_id[d] for d in entry["active_doc_ids"]])
            active_orders = _permutations(strata, int(entry["active_seed"]))
            active_samples = [
                (np.array([indices[d] for d in order[:cell["n_s"]]]), cell["N_s"])
                for order, cell in zip(active_orders.values(), active_cells)
            ]

            entry["uniform_dr_doc_ids"] = ids[uniform_selected].tolist()
            uniform_ht[draw] = uniform_weights @ outcomes[uniform_selected] / scale
            uniform_ht_plugin[draw] = (
                original.stratified_variance(outcomes, uniform_samples) / scale**2
            )
            for method, selected, weights, samples in (
                (UNIFORM_DR, uniform_selected, uniform_weights, uniform_samples),
                (ACTIVE_DR, active_selected, active_weights, active_samples),
            ):
                observed = outcomes[selected]
                control = original.cross_fitted_control(x, folds, selected, weights, observed)
                residuals = np.zeros_like(outcomes)
                residuals[selected] = observed - control[selected]
                fold_estimates[method][draw] = fold_contributions(
                    control, residuals, selected, weights, fold_rows, scale
                )
                plugin[method][draw] = original.stratified_variance(residuals, samples) / scale**2

        uniform_dr = fold_estimates[UNIFORM_DR].sum(axis=1)
        uniform_dr_cover = abs(uniform_dr - truth) <= 1.96 * np.sqrt(plugin[UNIFORM_DR])
        uniform_ht_cover = abs(uniform_ht - truth) <= 1.96 * np.sqrt(uniform_ht_plugin)
        record["matched_fold_uniform_ht"] = {}
        record["between_fold_covariance"] = {}
        for j, target in enumerate(original.TARGETS):
            record["metrics"][target][UNIFORM_DR] = original.summarize(
                uniform_dr[:, j], truth[j], 0, uniform_dr_cover[:, j]
            )
            record["matched_fold_uniform_ht"][target] = original.summarize(
                uniform_ht[:, j], truth[j], 0, uniform_ht_cover[:, j]
            )
            covariance = {
                method: covariance_diagnostic(values[:, :, j], plugin[method][:, j])
                for method, values in fold_estimates.items()
            }
            np.testing.assert_allclose(
                covariance[ACTIVE_DR]["var_full"], record["metrics"][target][ACTIVE_DR]["sd"]**2,
                rtol=1e-12, atol=0,
            )
            record["between_fold_covariance"][target] = covariance


def verify_original_rows(results):
    """Require identical JSON serialization for every original metric row."""
    path = original.ROOT / "runs" / "active_audit_mc_sim" / "results.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    count = 0
    for budget, record in reference["budgets"].items():
        for target, rows in record["metrics"].items():
            for method, expected in rows.items():
                actual = results["budgets"][budget]["metrics"][target][method]
                if json.dumps(actual, separators=(",", ":")) != json.dumps(
                    expected, separators=(",", ":")
                ):
                    raise ValueError(f"Original row differs for {budget}, {target}, {method}")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = (original.ROOT / args.output_dir).resolve()
    if output != OUTPUT:
        parser.error(f"--output-dir must resolve to {OUTPUT}")

    processed = original.ROOT / "data" / "processed"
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
        {"doc_id": doc["doc_id"], "fold": doc["fold"], "original": original.triples(doc["orig_labels"]),
         "sentences": [{m["sent_id"] for m in cluster} for cluster in doc["vertexSet"]]}
        for doc in documents
    ]
    design, x, tail, sentences, pair_counts, probabilities = original.freeze_design(weak_docs, relations)
    outcomes = original.score_outcomes(documents, weak_docs, tail, sentences, pair_counts, probabilities)
    budgets = original.simulate(design, x, outcomes)
    add_diagnostics(budgets, design, x, outcomes)
    results = {
        "input": str(source.relative_to(original.ROOT)),
        "sha256": digest,
        "population_docs": len(documents),
        "replicates": original.DRAWS,
        "master_seed": original.SEED,
        "numpy_version": np.__version__,
        "score": "cross-sentence pair density + original bottom-50%-relation pair count",
        "tail_relation_ids": sorted(tail),
        "budgets": budgets,
    }
    count = verify_original_rows(results)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "results.json"
    temporary_path = result_path.with_suffix(".json.tmp")
    try:
        temporary_path.write_text(
            json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(result_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Completed {original.DRAWS:,} draws per budget. Verified {count} original rows.")
    print(f"Results saved in {result_path.relative_to(original.ROOT)}.")


if __name__ == "__main__":
    main()
