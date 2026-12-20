#!/usr/bin/env python3
"""Freeze paid-dev operating points, then score the major-revision checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUNS = ROOT / "runs"
SUITE = RUNS / "phase3_major_revision"
OUTPUT = RUNS / "final_sealed_test_major_revision"
DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw"
SEEDS = (1337, 2027)
NEW_DRAWS = (3407, 4517, 5627)
HARD = "finetune_atgl_a16.5"
SOFT = "soft_atgl_paired_a8.0"
ATLOSS = "soft_atloss_paired_lg1.0"
BCE = "soft_bce_paired_pw"
BEST = "soft_bce_paired_bestpw"
WEIGHTS = {"b10": (1.0, 4.0, 7.0), "b05": (1.0, 7.0)}
POLICIES = ("natural", "delta_dev_f1", "delta_dev_pmatch")
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def primary_runs():
    """Map audit draw, budget, and arm to a checkpoint directory."""
    runs = {}
    for seed in SEEDS:
        archived = RUNS / f"phase1_roberta_large/s{seed}"
        wave1 = SUITE / f"wave1_loss_attr/s{seed}"
        for budget, weights in WEIGHTS.items():
            for arm in (HARD, SOFT):
                runs[seed, budget, arm] = archived / f"{budget}_{arm}"
            for arm in (ATLOSS, *(f"{BCE}{pw}" for pw in weights)):
                runs[seed, budget, arm] = wave1 / f"{budget}_{arm}"
    for draw in NEW_DRAWS:
        for arm in (HARD, SOFT, BEST):
            runs[draw, "b05", arm] = SUITE / f"wave2_5pct_draws/a{draw}/b05_{arm}"
    return runs


def checkpoint_specs(runs):
    specs = {directory: runs[draw, budget, HARD]
             for (draw, budget, _), directory in runs.items()}
    for seed in SEEDS:
        archived = RUNS / f"phase1_roberta_large/s{seed}"
        for name in ("atlop_orig", "atlop_oracle", "atlop_oracle_atgl",
                     "b10_finetune", "b10_soft_atgl_paired_a6.0"):
            specs[archived / name] = runs[seed, "b10", HARD]
    for draw in NEW_DRAWS:
        for fold in range(5):
            teacher = SUITE / f"audit_imputer_b05/a{draw}/folds/fold_{fold}"
            specs[teacher] = runs[draw, "b05", HARD]
    return specs


def pick_wave2_weight(runs):
    """Use only mean natural paid-dev F1 across the two Wave 1 training seeds."""
    from src.train import digest, evaluation_data, file_digest, read_json

    dev, _ = evaluation_data(SimpleNamespace(data_dir=DATA, dev_track="audit_split_dev"),
                             "audit_split_dev")
    dev_hash = digest(dev)
    scores = {}
    for pw in WEIGHTS["b05"]:
        scores[pw] = []
        for seed in SEEDS:
            directory = runs[seed, "b05", f"{BCE}{pw}"]
            record = read_json(directory / "audit_split_dev/metrics.json")
            config = read_json(directory / "config.json")
            if (len(dev) != 29 or record["eval_split"] != "audit_split_dev"
                    or record["gold_sha256"] != dev_hash
                    or record["checkpoint_sha256"] != file_digest(directory / "best.pt")
                    or (config["variant"], config["seed"], config["audit_seed"],
                        config["budget"], config["bce_pos_weight"])
                    != ("soft_bce_paired", seed, seed, 0.05, pw)
                    or not 0 <= record["f1"] <= 1):
                raise ValueError(f"Invalid Wave 1 paid-dev record: {directory}")
            scores[pw].append(record["f1"])
    selected = max(scores, key=lambda pw: (mean(scores[pw]), -pw))
    return {"pos_weight": selected, "natural_f1_by_seed": {str(k): v for k, v in scores.items()}}


def infer(directory, docs, rel2id, device):
    """Return dense FP32 margins and the relation top four from raw logits."""
    import numpy as np
    import torch
    from scripts.run_final_sealed_eval import load_frozen_model
    from src.train import dataset, forward, microbatch

    model, tokenizer, args, config = load_frozen_model(directory / "best.pt", rel2id, device, False)
    if args.max_pred_per_pair != 4 or config["dev_track"] != "audit_split_dev":
        raise ValueError(f"Expected paid dev and top-four decoding: {directory}")
    if {doc["doc_id"] for doc in docs if "doc_id" in doc} & set(config["audited_ids"]):
        raise ValueError(f"Evaluation documents overlap audited training documents: {directory}")
    model.eval()
    encoded = dataset(docs, tokenizer, rel2id, args, "rev")
    with torch.inference_mode():
        for index in range(len(encoded)):
            batch = microbatch(encoded, index)
            logits = forward(model, batch, args, bf16=False)["logits"].float()
            relations = logits[:, 1:]
            top = relations.topk(min(4, relations.shape[1]), dim=-1).indices
            margins = (relations - logits[:, :1]).cpu().numpy()
            if not np.isfinite(margins).all():
                raise ValueError(f"Nonfinite margins in {directory}, document {index}")
            yield margins, top.cpu().numpy()


def label_matrix(doc, pairs, rel2id, shape):
    import numpy as np

    indices = {pair: index for index, pair in enumerate(pairs)}
    target = np.zeros(shape, dtype=bool)
    for label in doc["labels"]:
        target[indices[label["h"], label["t"]], rel2id[label["r"]] - 1] = True
    return target


def dev_scores(directory, docs, rel2id, device):
    import numpy as np
    from src.data import canonical_pairs

    scores, targets = [], []
    gold_count = 0
    for doc, (margins, top) in zip(docs, infer(directory, docs, rel2id, device), strict=True):
        pairs = canonical_pairs(len(doc["vertexSet"]))
        target = label_matrix(doc, pairs, rel2id, margins.shape)
        scores.append(np.take_along_axis(margins, top, axis=1).ravel())
        targets.append(np.take_along_axis(target, top, axis=1).ravel())
        gold_count += int(target.sum())
    return np.concatenate(scores), np.concatenate(targets), gold_count


def operating_points(scores, correct, gold_count, precision_floor):
    """Sweep distinct top-four margin ties under the strict delta rule."""
    import numpy as np

    order = np.argsort(scores)[::-1]
    ranked = scores[order].astype(np.float64)
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True]) if ranked.size else []
    deltas = np.r_[np.nextafter(ranked[ends], -np.inf) if ranked.size else [],
                   ranked[0] if ranked.size else 0., 0.]
    count = np.searchsorted(-ranked, -deltas, side="left")
    tp = np.r_[0, np.cumsum(correct[order], dtype=np.int64)][count]
    precision = tp / np.maximum(count, 1)
    recall = tp / max(gold_count, 1)
    f1 = 2.0 * tp / np.maximum(gold_count + count, 1)

    def record(index):
        return {"delta": float(deltas[index]), "f1": float(f1[index]),
                "precision": float(precision[index]), "recall": float(recall[index]),
                "predicted_triples": int(count[index])}

    def best(indices, objective):
        return max(indices, key=lambda i: (objective[i], precision[i], -abs(deltas[i]), deltas[i]))

    eligible = np.flatnonzero((count > 0) & (precision >= precision_floor))
    return {
        "natural": record(-1),
        "delta_dev_f1": record(best(range(len(deltas)), f1)),
        "delta_dev_pmatch": record(best(eligible, recall)) if eligible.size else None,
        "precision_floor": precision_floor,
    }


def freeze_dev(specs, runs, rel2id, device):
    from src.train import digest, evaluation_data, file_digest, read_json, save_json

    path = OUTPUT / "frozen_paid_dev.json"
    dev, _ = evaluation_data(SimpleNamespace(data_dir=DATA, dev_track="audit_split_dev"),
                             "audit_split_dev")
    if len(dev) != 29:
        raise ValueError("Expected 29 paid-dev documents")
    selection = pick_wave2_weight(runs)
    for draw in NEW_DRAWS:
        cfg = read_json(runs[draw, "b05", BEST] / "config.json")
        if cfg["bce_pos_weight"] != selection["pos_weight"]:
            raise ValueError(f"Wave 2 draw {draw} used a different paid-dev-selected weight")
    hashes = {str(p.relative_to(RUNS)): file_digest(p / "best.pt") for p in specs}
    identity = {"paid_dev_sha256": digest(dev), "checkpoint_sha256": hashes,
                "wave2_selection": selection}
    if path.is_file():
        frozen = read_json(path)
        if frozen["identity"] != identity:
            raise ValueError("Checkpoint or paid-dev inputs differ from the frozen evaluation")
        return frozen
    if (OUTPUT / "sealed_inputs.json").exists():
        raise ValueError("Sealed inputs already opened without the frozen paid-dev record")

    references = {}
    points = {}
    for directory, hard in sorted(specs.items(), key=lambda item: item[0] != item[1]):
        print(f"Paid dev {directory.relative_to(RUNS)}", flush=True)
        scores, targets, gold_count = dev_scores(directory, dev, rel2id, device)
        if directory == hard:
            natural = scores > 0
            references[hard] = float(targets[natural].sum() / max(natural.sum(), 1))
        points[str(directory.relative_to(RUNS))] = operating_points(
            scores, targets, gold_count, references[hard],
        )
    best_f1_policy = {}
    for budget, weights in WEIGHTS.items():
        scores = {str(pw): mean(points[str(runs[s, budget, f"{BCE}{pw}"].relative_to(RUNS))]
                                ["delta_dev_f1"]["f1"] for s in SEEDS) for pw in weights}
        best_f1_policy[budget] = {"pos_weight": float(max(scores, key=lambda k: (scores[k], -float(k)))),
                                  "mean_optimized_f1": scores}
    frozen = {"identity": identity, "operating_points": points, "best_f1_policy": best_f1_policy}
    save_json(path, frozen)
    return frozen


def load_views(rel2id, re2_dir):
    import numpy as np
    from scripts.run_final_sealed_eval import align_re2_view, resolve_re2_views
    from src.data import canonical_pairs
    from src.train import evaluation_data, file_digest, read_json

    sealed = SimpleNamespace(data_dir=DATA, raw_dir=RAW, eval_split="test_sealed")
    gold, original = evaluation_data(sealed, "test_sealed")
    if len(gold) != 500:
        raise ValueError("Expected the official 500-document sealed Re-DocRED test")
    path = dict(resolve_re2_views(re2_dir)).get("re2docred_test_gn_sl")
    if path is None:
        raise FileNotFoundError("Re²-DocRED Test_GN+SL file is required")
    projected, entity_maps, coverage = align_re2_view(gold, read_json(path), rel2id)
    if not projected or not coverage["projected_gold_triples"]:
        raise ValueError("Re²-DocRED projection has no usable gold triples")
    base = {}
    eligible_rows = {}
    by_title = {doc["title"]: doc for doc in projected}
    for doc in gold:
        title = doc["title"]
        if title not in entity_maps:
            continue
        emap = entity_maps[title]
        # Re²-only nodes are outside the shared candidate space.
        mapped = set(emap.values())
        target = by_title[title]
        target["vertexSet"] = [
            [mention for mention in cluster if mention.get("sent_id") is not None]
            if index in mapped else []
            for index, cluster in enumerate(target["vertexSet"])
        ]
        base[title] = {"title": title, "orig_labels": [
            {"h": emap[label["h"]], "t": emap[label["t"]], "r": label["r"]}
            for label in doc["labels"] if label["h"] in emap and label["t"] in emap
        ]}
        pairs = canonical_pairs(len(doc["vertexSet"]))
        rows = np.array([i for i, (h, t) in enumerate(pairs) if h in emap and t in emap],
                        dtype=np.int64)
        eligible_rows[title] = rows, [(emap[pairs[i][0]], emap[pairs[i][1]]) for i in rows]
    views = {
        "redocred_test": (gold, original),
        "re2docred_test_gn_sl": (projected, list(base.values())),
    }
    meta = {"redocred_test_sha256": read_json(DATA / "test_sealed_meta.json")["sha256"],
            "re2_test_gn_sl_sha256": file_digest(path), "re2_projection": coverage}
    return gold, views, entity_maps, eligible_rows, meta


def document_counts(predictions, docs):
    """Return (gold, predicted, true positive) in the fixed dataset document order."""
    from src.metrics import _gold_set, _prediction_set

    gold, predicted = _gold_set(docs), _prediction_set(predictions)
    counts = [Counter(key[0] for key in keys) for keys in (gold, predicted, gold & predicted)]
    return [[c[doc["title"]] for c in counts] for doc in docs]


def score_model(directory, points, rel2id, device, gold, views, entity_maps, eligible_rows, facts):
    import numpy as np
    from sklearn.metrics import average_precision_score
    from scripts.run_final_sealed_eval import project_predictions_to_re2
    from src.data import canonical_pairs
    from src.metrics import evaluate_comprehensive

    rels = {index - 1: pid for pid, index in rel2id.items() if index}
    possible = {policy: [] for policy in POLICIES if points[policy] is not None}
    projected = {doc["title"]: doc for doc in views["re2docred_test_gn_sl"][0]}
    rankings = {view: ([], []) for view in views}
    for doc, (margins, top) in zip(gold, infer(directory, gold, rel2id, device), strict=True):
        title = doc["title"]
        pairs = canonical_pairs(len(doc["vertexSet"]))
        for policy, predictions in possible.items():
            keep = np.take_along_axis(margins, top, axis=1).astype(np.float64) > points[policy]["delta"]
            for row, col in zip(*keep.nonzero()):
                h, t = pairs[row]
                predictions.append({"title": title, "h_idx": h, "t_idx": t, "r": rels[top[row, col]]})
        scores, targets = rankings["redocred_test"]
        scores.append(margins.ravel())
        targets.append(label_matrix(doc, pairs, rel2id, margins.shape).ravel())
        if title in projected:
            rows, pairs_re2 = eligible_rows[title]
            block = margins[rows]
            scores, targets = rankings["re2docred_test_gn_sl"]
            scores.append(block.ravel())
            targets.append(label_matrix(projected[title], pairs_re2, rel2id, block.shape).ravel())

    result = {}
    for view, (docs, aligned) in views.items():
        scores, targets = rankings.pop(view)
        auprc = float(average_precision_score(np.concatenate(targets), np.concatenate(scores)))
        del scores, targets
        result[view] = {"auprc": auprc, "operating_points": {}}
        for policy in POLICIES:
            if policy not in possible:
                result[view]["operating_points"][policy] = None
                continue
            preds = possible[policy]
            if view == "re2docred_test_gn_sl":
                preds = project_predictions_to_re2(preds, entity_maps, rel2id)
            metrics = evaluate_comprehensive(preds, docs, aligned, facts[0], facts[1],
                                             rel2id=rel2id, train_relation_freqs=facts[2])
            metrics.update(predicted_triples=len(preds), auprc=auprc)
            result[view]["operating_points"][policy] = {
                "metrics": metrics, "document_counts": document_counts(preds, docs),
            }
    return result


def paired_bootstrap(counts_a, counts_b, frequencies):
    """Bootstrap micro-F1 differences on shared document indices."""
    import numpy as np

    def f1(counts):
        return 2.0 * counts[..., 2] / np.maximum(counts[..., 0] + counts[..., 1], 1)

    a, b = np.asarray(counts_a), np.asarray(counts_b)
    if a.shape != b.shape or a.shape != (frequencies.shape[1], 3) or not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("Paired bootstrap requires identical ordered gold documents")
    draws = f1(frequencies @ a) - f1(frequencies @ b)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "delta_f1": float(f1(a.sum(0)) - f1(b.sum(0))),
        "ci_low": float(low), "ci_high": float(high),
        "p_boot": min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean()))),
    }


def describe(values):
    if any(value is None for value in values):
        return {"n": len(values), "values": values, "mean": None, "sample_sd": None}
    return {"n": len(values), "values": values, "mean": mean(values), "sample_sd": stdev(values)}


def compare_models(results, runs, frozen, views):
    import numpy as np

    wave2_pw = frozen["identity"]["wave2_selection"]["pos_weight"]
    best_for_draw = {draw: f"{BCE}{wave2_pw}" if draw in SEEDS else BEST for draw in (*SEEDS, *NEW_DRAWS)}
    bootstrap, across_draws = {}, {}
    for view, (docs, _) in views.items():
        # One document resample is reused across all contrasts and audit draws.
        n = len(docs)
        frequencies = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
            n, np.full(n, 1.0 / n), size=N_RESAMPLES,
        ).astype(np.float64)

        def record(draw, budget, arm, policy):
            name = str(runs[draw, budget, arm].relative_to(RUNS))
            return results[name][view]["operating_points"][policy]

        rows = []
        for (draw, budget, arm) in runs:
            if arm == SOFT:
                continue
            for policy in POLICIES:
                a, b = record(draw, budget, SOFT, policy), record(draw, budget, arm, policy)
                comparison = (paired_bootstrap(a["document_counts"], b["document_counts"], frequencies)
                              if a is not None and b is not None else None)
                rows.append({"audit_draw": draw, "budget": budget, "a": SOFT, "b": arm,
                             "policy": policy, "bootstrap": comparison})
            if arm == HARD:
                a = record(draw, budget, SOFT, "delta_dev_pmatch")
                b = record(draw, budget, HARD, "natural")
                rows.append({"audit_draw": draw, "budget": budget, "a": SOFT, "b": HARD,
                             "policy": "delta_dev_pmatch vs natural",
                             "bootstrap": paired_bootstrap(a["document_counts"], b["document_counts"],
                                                           frequencies) if a is not None else None})
        for budget in WEIGHTS:
            pw = frozen["best_f1_policy"][budget]["pos_weight"]
            for draw in SEEDS:
                for policy in ("natural", "delta_dev_f1"):
                    a = record(draw, budget, SOFT, policy)
                    b = record(draw, budget, f"{BCE}{pw}", "delta_dev_f1")
                    rows.append({"audit_draw": draw, "budget": budget, "a": SOFT,
                                 "b": f"{BCE}{pw} (paid-dev selected)",
                                 "policy": f"{policy} vs delta_dev_f1",
                                 "bootstrap": paired_bootstrap(a["document_counts"], b["document_counts"],
                                                               frequencies)})
        bootstrap[view] = rows

        across_draws[view] = {}
        for policy in POLICIES:
            arms = {
                arm: [record(draw, "b05", best_for_draw[draw] if arm == BEST else arm, policy)
                      for draw in best_for_draw] for arm in (SOFT, BEST, HARD)
            }
            summaries = {}
            for arm, records in arms.items():
                summaries[arm] = {
                    metric: describe([r["metrics"][metric] if r is not None else None for r in records])
                    for metric in METRICS
                }
            contrasts = {}
            for comparator in (BEST, HARD):
                a, b = arms[SOFT], arms[comparator]
                differences = {}
                for metric in METRICS:
                    left, right = summaries[SOFT][metric]["values"], summaries[comparator][metric]["values"]
                    differences[metric] = describe([
                        x - y if x is not None and y is not None else None
                        for x, y in zip(left, right, strict=True)
                    ])
                pooled = None
                if all(r is not None for r in a + b):
                    pa, pb = (np.asarray([r["document_counts"] for r in arm]).sum(0) for arm in (a, b))
                    pooled = paired_bootstrap(pa, pb, frequencies)
                contrasts[comparator] = {"paired_differences": differences,
                                         "pooled_document_bootstrap": pooled}
            across_draws[view][policy] = {"metrics": summaries, "contrasts": contrasts}
    return bootstrap, across_draws


METRICS = {
    "f1": "Micro-F1", "ign_f1_orig": "Ign-F1", "precision": "Precision",
    "recall": "Recall", "inter_f1": "Cross-sentence F1",
    "long_tail_bottom50_f1": "Bottom-half long-tail F1",
    "revised_only_recall": "Revised-only recall", "predicted_triples": "Predicted triples",
    "auprc": "AUPRC",
}


def markdown(report):
    def fmt(value, metric="f1"):
        if value is None:
            return "—"
        if metric == "predicted_triples":
            return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"
        return f"{100 * value:.2f}"

    def statistic(description, metric="f1"):
        return f"{fmt(description['mean'], metric)} ± {fmt(description['sample_sd'], metric)}"

    def interval(comparison):
        if comparison is None:
            return ["—"] * 3
        return [fmt(comparison["delta_f1"]),
                f"[{fmt(comparison['ci_low'])}, {fmt(comparison['ci_high'])}]",
                f"{comparison['p_boot']:.4g}"]

    def row(items):
        return "| " + " | ".join(map(str, items)) + " |"

    frozen = report["frozen_paid_dev"]
    selected = frozen["identity"]["wave2_selection"]["pos_weight"]
    lines = [
        "# Major revision sealed evaluation", "",
        f"Wave 2 Soft-BCE positive weight from mean natural paid-dev F1 **{selected}**.",
        "The joint paid-dev choices maximize mean optimized F1 across both Wave 1 seeds. "
        + ", ".join(f"{budget} uses {item['pos_weight']}"
                    for budget, item in frozen["best_f1_policy"].items()) + ".",
        "AUPRC is average precision over all eligible margins. Re² revised-only recall uses "
        "the additions over projected Re-DocRED gold.", "",
        "The three new draws share the archived seed-1337 warm start. The two archived draws "
        "use their original seed-specific warm starts. Pooled intervals resample shared test "
        "documents with the same multiplicity in all five draws.", "",
        "Rates below are percentages. F1 differences and their 95% bootstrap intervals are in "
        "percentage points. An em dash marks unavailable results.", "",
    ]

    def table(headers):
        lines.extend(["", row(headers), row(["---"] * len(headers))])

    for view, comparisons in report["bootstrap"].items():
        lines.extend(["", f"## {view}"])
        table(["Checkpoint", "Rule", "δ", *METRICS.values()])
        for name, result in report["models"].items():
            for policy, record in result[view]["operating_points"].items():
                point = frozen["operating_points"][name][policy]
                lines.append(row([name, policy, f"{point['delta']:.8g}" if point else "—",
                                  *(fmt(record[metric], metric) if record else "—" for metric in METRICS)]))
        lines.extend(["", "### Paired document bootstrap"])
        table(["Audit draw", "Budget", "A", "B", "Rule", "Δ F1", "95% CI", "p_boot"])
        for item in comparisons:
            lines.append(row([item[key] for key in ("audit_draw", "budget", "a", "b", "policy")]
                             + interval(item["bootstrap"])))
        lines.extend(["", "### Across five audit draws"])
        table(["Rule", "Arm", *METRICS.values()])
        for policy, aggregate in report["across_draws"][view].items():
            for arm, metrics in aggregate["metrics"].items():
                lines.append(row([policy, arm, *(statistic(metrics[m], m) for m in METRICS)]))
        table(["Rule", "Soft-ATGL minus", "Paired mean ± sample SD", "Pooled Δ F1", "95% CI", "p_boot"])
        for policy, aggregate in report["across_draws"][view].items():
            for arm, contrast in aggregate["contrasts"].items():
                lines.append(row([policy, arm, statistic(contrast["paired_differences"]["f1"]),
                                  *interval(contrast["pooled_document_bootstrap"])]))
    return "\n".join(lines) + "\n"


def evaluate(args, runs):
    from src.data import load_rel2id
    from src.train import atomic_write, digest, file_digest, read_json, save_json

    specs = checkpoint_specs(runs)
    for directory in specs:
        for filename in ("best.pt", "metrics.json"):
            if not (directory / filename).is_file():
                raise FileNotFoundError(f"Incomplete training run: {directory / filename}")
    rel2id = load_rel2id(DATA / "rel2id.json")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = freeze_dev(specs, runs, rel2id, args.device)
        gold, views, maps, eligible_rows, meta = load_views(rel2id, args.re2_dir)
        metric_files = ("train_facts_orig.json", "train_facts_distant.json", "manifest.json", "rel2id.json")
        meta["metric_inputs_sha256"] = {filename: file_digest(DATA / filename) for filename in metric_files}
        meta["aligned_original_sha256"] = digest(views["redocred_test"][1])
        meta["frozen_paid_dev_sha256"] = digest(frozen)
        meta["device"] = args.device
        inputs = OUTPUT / "sealed_inputs.json"
        if inputs.exists() and read_json(inputs) != meta:
            raise ValueError("Sealed scoring inputs differ from the previously opened evaluation")
        if not inputs.exists():
            save_json(inputs, meta)

        orig_facts, distant_facts, manifest = (read_json(DATA / f) for f in metric_files[:3])
        facts = set(map(tuple, orig_facts)), set(map(tuple, distant_facts)), manifest["train_relation_freqs"]
        results = {}
        for directory in specs:
            name = str(directory.relative_to(RUNS))
            path = OUTPUT / "models" / name / "scores.json"
            if path.is_file():
                cached = read_json(path)
                if cached["identity"] != meta:
                    raise ValueError(f"Cached sealed scoring inputs differ: {path}")
                results[name] = cached["scores"]
                continue
            print(f"Sealed scoring {name}", flush=True)
            results[name] = score_model(directory, frozen["operating_points"][name], rel2id,
                                        args.device, gold, views, maps, eligible_rows, facts)
            save_json(path, {"identity": meta, "scores": results[name]})

        bootstrap, across = compare_models(results, runs, frozen, views)
        # Per-document bootstrap counts stay in the per-model scoring records.
        model_metrics = {
            name: {view: {"operating_points": {
                policy: record["metrics"] if record is not None else None
                for policy, record in scored["operating_points"].items()
            }} for view, scored in result.items()} for name, result in results.items()
        }
        report = {"sealed_inputs": meta, "frozen_paid_dev": frozen, "audit_draws": [*SEEDS, *NEW_DRAWS],
                  "bootstrap_seed": BOOTSTRAP_SEED, "n_resamples": N_RESAMPLES,
                  "bootstrap": bootstrap, "across_draws": across, "models": model_metrics,
                  "pooled_bootstrap_unit": "shared test-document index across all five audit draws"}
        save_json(OUTPUT / "summary.json", report)
        atomic_write(OUTPUT / "summary.md", lambda stream: stream.write(markdown(report)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--confirm-frozen-unseal", action="store_true")
    mode.add_argument("--pick-wave2-bce-weight", action="store_true",
                      help="print the Wave 1 paid-dev-only selection and exit")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--re2-dir", type=Path)
    args = parser.parse_args(argv)
    runs = primary_runs()
    if args.pick_wave2_bce_weight:
        print(pick_wave2_weight(runs)["pos_weight"])
    else:
        evaluate(args, runs)


if __name__ == "__main__":
    main()
