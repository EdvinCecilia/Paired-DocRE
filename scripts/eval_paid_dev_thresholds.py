#!/usr/bin/env python3
"""Select frozen offsets on development data, then score the sealed test."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from eval_matched_precision_and_teachers import (
    CAP, ROOT, SEEDS, SealedCandidates, archived_predictions, metrics, model_specs,
    read_json, sealed_inputs, top_four,
)
from run_final_sealed_eval import load_frozen_model

DATA = ROOT / "data/processed"
RUNS = ROOT / "runs"
OUTPUT = RUNS / "final_sealed_test_major_revision/paid_dev_prospective"
SEALED_CACHE = RUNS / "final_sealed_test_matched_ablations/margins"
REPORT = ROOT / "runs/paid_dev_prospective_thresholds.md"
PAID, PUBLIC = "paid_dev_29", "dev_clean_499"
A6 = "b10_soft_atgl_paired_a6.0"
N_DRAWS = 10_000


def checkpoints():
    models = {k: v for k, v in model_specs().items() if k.startswith("roberta_")}
    for seed in SEEDS:
        models[f"roberta_{A6}_s{seed}"] = RUNS / "phase1_roberta_large" / f"s{seed}" / A6 / "best.pt"
    return dict(sorted(models.items()))


def short_path(path):
    return str(path.relative_to(ROOT))


def dev_inputs(split):
    from src.data import load_rel2id
    from src.train import evaluation_data, file_digest

    if split == PAID:
        args = SimpleNamespace(data_dir=DATA, dev_track="audit_split_dev")
        docs, _ = evaluation_data(args, args.dev_track)
        paths = [DATA / "paired_train.json", DATA / "audit_manifests.json"]
        ids = read_json(paths[1])["audit_split_dev"]["paid_dev_ids"]
        if sorted(doc["doc_id"] for doc in docs) != sorted(set(ids)) or len(docs) != 29:
            raise ValueError("Unexpected paid development set")
    else:
        paths = [DATA / "dev_clean.json"]
        docs = read_json(paths[0])
        if len(docs) != 499:
            raise ValueError("Unexpected public development set")
    relpath = DATA / "rel2id.json"
    inputs = {short_path(p): file_digest(p) for p in (*paths, relpath)}
    return docs, load_rel2id(relpath), inputs


class Inference:
    """Reuse the frozen model architecture and canonical singleton inputs."""

    def __init__(self, docs, rel2id, device):
        import torch

        torch.set_num_threads(4 if device == "cuda" else min(12, len(os.sched_getaffinity(0))))
        self.docs = docs
        self.rel2id = rel2id
        self.device = device
        self.model = None

    def margins(self, checkpoint):
        import torch
        from src.train import dataset, forward, microbatch

        if self.model is None:
            model, tokenizer, args, cfg = load_frozen_model(
                checkpoint, self.rel2id, self.device, False,
            )
            self.model, self.args = model.eval(), args
            self.config = cfg
            data = dataset(self.docs, tokenizer, self.rel2id, args, "rev")
            inputs = ("input_ids", "attention_mask", "hts", "entity_pos", "num_pairs")
            self.batches = [
                {key: batch[key] for key in inputs}
                for i in range(len(data))
                for batch in (microbatch(data, i),)
            ]
        else:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            cfg = ckpt["config"]
            for key in ("model_name_or_path", "max_seq_length", "emb_size", "block_size",
                        "max_pred_per_pair", "rel2id"):
                if cfg.get(key) != self.config.get(key):
                    raise ValueError(f"Incompatible architecture or preprocessing for {checkpoint}: {key}")
            self.model.load_state_dict(ckpt["model"])
        if self.args.max_pred_per_pair != CAP or not cfg["select_last"] or cfg["dev_track"] != "audit_split_dev":
            raise ValueError(f"Unexpected frozen checkpoint configuration: {checkpoint}")
        if {doc.get("doc_id") for doc in self.docs} & set(cfg.get("audited_ids", ())):
            raise ValueError(f"Calibration documents overlap revised training labels for {checkpoint}")
        parts = []
        with torch.inference_mode():
            for batch in self.batches:
                logits = forward(self.model, batch, self.args, bf16=False)["logits"].float()
                parts.append(logits[:, 1:] - logits[:, :1])
            margins = torch.cat(parts).cpu().numpy()
        if not np.isfinite(margins).all():
            raise ValueError(f"Non-finite margins: {checkpoint}")
        return margins


class Candidates(SealedCandidates):
    def top(self, margins):
        if margins.shape != self.truth.shape or margins.dtype != np.float32:
            raise ValueError("Unexpected margin array dtype or shape")
        scores, indices = top_four(margins)
        return scores, np.take_along_axis(self.truth, indices, axis=1)

    def counts_at(self, scores, hits, offset):
        keep = scores > np.float32(offset)
        counts = np.zeros((len(self.docs), 2), dtype=np.int64)
        np.add.at(counts[:, 0], self.pair_docs, (keep & hits).sum(axis=1))
        np.add.at(counts[:, 1], self.pair_docs, keep.sum(axis=1))
        return counts


class DevSweep:
    """Enumerate every decision set reachable by a strict float32 threshold."""

    def __init__(self, scores, hits, gold):
        flat = scores.ravel()
        order = np.argsort(flat, stable=True)[::-1]
        descending = flat[order]
        ends = np.r_[np.flatnonzero(descending[:-1] != descending[1:]), len(flat) - 1]
        self.tp = np.r_[0, np.cumsum(hits.ravel()[order])[ends]]
        self.pred = np.r_[0, ends + 1]
        self.gold = gold
        # Each prefix is feasible on [first excluded, last included). Use the
        # float32 offset in that interval closest to zero, including empty/all.
        boundary = descending[ends]
        lower = np.r_[boundary, np.float32(-np.inf)]
        upper = np.r_[np.float32(np.inf), np.nextafter(boundary, np.float32(-np.inf))]
        self.delta = np.clip(np.float32(0), lower, upper)
        self.natural_index = int(np.flatnonzero(self.delta == 0).item())

    def row(self, index):
        return {"delta": float(self.delta[index]),
                **metrics(self.tp[index], self.pred[index], self.gold)}

    def nearest(self, candidates):
        return candidates[np.lexsort((self.delta[candidates], np.abs(self.delta[candidates])))[0]]

    def best_f1(self):
        denom = self.pred + self.gold
        preliminary = np.argmax(self.tp / denom)
        tied = np.flatnonzero(self.tp * denom[preliminary] == self.tp[preliminary] * denom)
        return self.row(self.nearest(tied))

    def match(self, floor):
        baseline_tp, baseline_n = floor["true_positives"], floor["predictions"]
        eligible = (self.pred > 0) & (self.tp * max(baseline_n, 1) >= baseline_tp * self.pred)
        if not eligible.any():
            return None
        # Among maximum-recall points, prefer higher precision, then |delta|.
        hit_max = self.tp[eligible].max()
        tied = np.flatnonzero(eligible & (self.tp == hit_max))
        if hit_max:
            tied = tied[self.pred[tied] == self.pred[tied].min()]
        return {**self.row(self.nearest(tied)), "precision_floor": floor["precision"]}


def anchors(label):
    seed = label.rsplit("_", 1)[1]
    budget = label.split("_")[1]
    if budget == "b100":
        return f"roberta_b100_oracle_atgl_{seed}", f"roberta_b100_oracle_atloss_{seed}"
    hard = f"roberta_{budget}_finetune_atgl_a16.5_{seed}"
    # The only named fine-tuned ATLoss baseline is at 10%. For the 5%
    # arms it supplies the requested alternative, as a cross-budget check.
    atloss = f"roberta_b10_finetune_{seed}"
    return hard, atloss


def infer_dev(split, device):
    from src.train import file_digest, save_json

    docs, rel2id, inputs = dev_inputs(split)
    candidates = Candidates(docs, rel2id)
    directory = OUTPUT / split
    directory.mkdir(parents=True, exist_ok=True)
    inf = Inference(docs, rel2id, device)
    all_models = {}
    stage_start = time.perf_counter()
    for label, checkpoint in checkpoints().items():
        # Compute the hash after inference to avoid counting the extra SHA read
        # in the per-checkpoint inference timing.
        cache = directory / f"{label}.npy"
        sidecar = cache.with_suffix(".json")
        identity = {"checkpoint": short_path(checkpoint), "inputs": inputs,
                    "dtype": "float32", "pair_order": "canonical_pairs"}
        if cache.exists() and sidecar.exists():
            prior = read_json(sidecar)
            if all(prior.get(key) == value for key, value in identity.items()):
                if prior["checkpoint_sha256"] == file_digest(checkpoint):
                    all_models[label] = prior
                    continue
        started = time.perf_counter()
        margins = inf.margins(checkpoint)
        elapsed = time.perf_counter() - started
        np.save(cache, margins, allow_pickle=False)
        record = {**identity, "checkpoint_sha256": file_digest(checkpoint),
                  "inference_seconds": elapsed, "device": device}
        save_json(sidecar, record)
        all_models[label] = record
        print(f"{split} {label}: {elapsed:.2f}s", flush=True)
    elapsed = time.perf_counter() - stage_start
    select_offsets(split, candidates, inputs, all_models, elapsed)


def select_offsets(split, candidates, inputs, all_models, elapsed):
    from src.train import save_json

    directory = OUTPUT / split
    sweeps = {}
    for label in all_models:
        margins = np.load(directory / f"{label}.npy", mmap_mode="r", allow_pickle=False)
        scores, hits = candidates.top(margins)
        sweeps[label] = DevSweep(scores, hits, candidates.gold)
    results = {}
    for label, sweep in sweeps.items():
        hard, atloss = anchors(label)
        floors = {
            "delta_dev_pmatch": hard,
            "delta_dev_pmatch_atloss": atloss,
        }
        points = {"natural": sweep.row(sweep.natural_index), "delta_dev_f1": sweep.best_f1()}
        for rule, anchor in floors.items():
            points[rule] = None if anchor is None else sweep.match(
                sweeps[anchor].row(sweeps[anchor].natural_index),
            )
        results[label] = {"points": points, "floor_checkpoint": floors,
                          "checkpoint_sha256": all_models[label]["checkpoint_sha256"]}
    save_json(OUTPUT / f"{split}_thresholds.json", {
        "split": split, "doc_count": len(candidates.docs),
        "doc_ids": [doc["doc_id"] for doc in candidates.docs] if split == PAID else None,
        "inputs": inputs, "cap": CAP, "threshold_operator": ">",
        "inference_devices": sorted({record["device"] for record in all_models.values()}),
        "timing": {"sum_checkpoint_inference_seconds": sum(
            m["inference_seconds"] for m in all_models.values()), "margin_stage_wall_seconds": elapsed},
        "models": results,
    })
    print(f"Frozen {split} offsets for {len(results)} checkpoints.", flush=True)


def test_margins(label, checkpoint, sha, checkpoint_sha):
    path = SEALED_CACHE / f"{label}.npy"
    sidecar = path.with_suffix(".json")
    if not path.exists() and not sidecar.exists():
        return None, None
    if read_json(sidecar) != {
        "checkpoint": short_path(checkpoint), "checkpoint_sha256": checkpoint_sha,
        "sealed_sha256": sha, "inference": "float32", "pair_order": "canonical_pairs",
    }:
        raise ValueError(f"Sealed margin provenance mismatch for {label}")
    return np.load(path, mmap_mode="r", allow_pickle=False), short_path(path)


def archived_counts(label, docs, candidates, offsets, checkpoint_sha):
    """Use archived positive predictions where their scores suffice."""
    directory = RUNS / "final_sealed_test" / label
    predictions, stored = archived_predictions(directory, docs)
    if stored["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError(f"Archived checkpoint differs for {label}")
    scores = np.asarray([item["score"] for item in predictions], dtype=np.float64)
    result = {}
    for rule, delta in offsets.items():
        if delta == 0:
            result[rule] = candidates.counts(predictions)
        elif delta > 0:
            threshold = 1 / (1 + np.exp(-np.float64(delta)))
            # Archived CUDA float32 sigmoid values have limited resolution.
            if np.min(np.abs(scores - threshold)) > 4 * np.finfo(np.float32).eps:
                result[rule] = candidates.counts(
                    [item for item, keep in zip(predictions, scores > threshold) if keep],
                )
    return result, short_path(directory / "redocred_test/test_predictions.json")


def offset_rules(thresholds, label):
    offsets = {"natural": 0.0}
    for split, frozen in thresholds.items():
        for rule, point in frozen["models"][label]["points"].items():
            if rule != "natural":
                offsets[f"{split}/{rule}"] = None if point is None else point["delta"]
    return offsets


def deltas_summary(observed, draws):
    lower, upper = np.quantile(draws, [0.025, 0.975])
    p_lower = np.mean(draws <= 0)
    p_upper = np.mean(draws >= 0)
    return {"delta_f1": float(observed), "ci95": [float(lower), float(upper)],
            "p_boot": float(min(1.0, 2 * min(p_lower, p_upper))),
            "resamples_le_zero": int(np.count_nonzero(draws <= 0)),
            "resamples_ge_zero": int(np.count_nonzero(draws >= 0))}


def contrasts(models, frequencies, gold_by_doc):
    gold_draws = frequencies @ gold_by_doc
    frequencies = frequencies.astype(np.float32)
    observed, draws = {}, {}
    for label, model in models.items():
        for rule, row in model["rules"].items():
            if "counts_by_doc" not in row:
                continue
            key = label, rule
            counts = np.asarray(row["counts_by_doc"], dtype=np.float32)
            tp, pred = (frequencies @ counts).T.astype(np.float64)
            draws[key] = 2 * tp / np.maximum(pred + gold_draws, 1)
            observed[key] = row["test"]["f1"]

    result, grouped = [], {}
    for label, model in models.items():
        if "_soft_atgl_paired_" not in label:
            continue
        for baseline_name, baseline in zip(("Hard-ATGL", "ATLoss FT"), anchors(label)):
            if baseline is None:
                continue
            for rule in model["rules"]:
                for baseline_rule in dict.fromkeys((rule, "natural")):
                    first, second = (label, rule), (baseline, baseline_rule)
                    if first not in observed or second not in observed:
                        stats = {"status": "unavailable"}
                    else:
                        diff = observed[first] - observed[second]
                        sampled = draws[first] - draws[second]
                        stats = deltas_summary(diff, sampled)
                        group = (label.rsplit("_", 1)[0], baseline_name, rule, baseline_rule)
                        grouped.setdefault(group, []).append((diff, sampled))
                    result.append({
                        "model": label, "baseline": baseline, "baseline_name": baseline_name,
                        "rule": rule, "baseline_rule": baseline_rule, **stats,
                    })
    means = [
        {"model": model, "baseline_name": baseline, "rule": rule, "baseline_rule": base_rule,
         **deltas_summary(np.mean([x for x, _ in data]), np.mean([y for _, y in data], axis=0))}
        for (model, baseline, rule, base_rule), data in grouped.items() if len(data) == len(SEEDS)
    ]
    return result, means


def score_sealed(missing_device, allow_partial):
    from src.train import file_digest, save_json

    thresholds, frozen_hashes = {}, {}
    for split in (PAID, PUBLIC):
        path = OUTPUT / f"{split}_thresholds.json"
        if path.is_file():
            thresholds[split] = read_json(path)
            frozen_hashes[split] = file_digest(path)
    if PAID not in thresholds or (PUBLIC not in thresholds and not allow_partial):
        raise ValueError("Freeze both development splits before sealed scoring")
    specs = checkpoints()
    relmap_path = DATA / "rel2id.json"
    relmap_sha = file_digest(relmap_path)
    for split in thresholds.values():
        if split["cap"] != CAP or set(split["models"]) != set(specs):
            raise ValueError("Frozen threshold inventory differs from checkpoint inventory")
        if split["inputs"][short_path(relmap_path)] != relmap_sha:
            raise ValueError("Relation mapping differs from frozen dev threshold inputs")
    docs, rel2id, test_sha = sealed_inputs()
    if len(docs) != 500:
        raise ValueError("Expected 500 official sealed test documents")
    candidates = Candidates(docs, rel2id)
    models = {}
    missing_inference = None
    for label, checkpoint in specs.items():
        checkpoint_sha = thresholds[PAID]["models"][label]["checkpoint_sha256"]
        if any(s["models"][label]["checkpoint_sha256"] != checkpoint_sha for s in thresholds.values()):
            raise ValueError(f"Frozen dev checkpoint identity differs between splits for {label}")
        offsets = offset_rules(thresholds, label)
        margins, source = test_margins(label, checkpoint, test_sha, checkpoint_sha)
        cached_counts = {}
        archived_source = None
        if margins is None:
            needed = {rule: delta for rule, delta in offsets.items() if delta is not None}
            cached_counts, archived_source = archived_counts(label, docs, candidates, needed, checkpoint_sha)
            if set(cached_counts) != set(needed) and missing_device:
                target = OUTPUT / f"{label}_sealed_margins.npy"
                sidecar = target.with_suffix(".json")
                identity = {"checkpoint_sha256": checkpoint_sha, "sealed_sha256": test_sha,
                            "pair_order": "canonical_pairs", "dtype": "float32", "device": missing_device}
                if target.is_file() and sidecar.is_file() and read_json(sidecar) == identity:
                    margins = np.load(target, mmap_mode="r", allow_pickle=False)
                else:
                    if file_digest(checkpoint) != checkpoint_sha:
                        raise ValueError(f"Checkpoint differs from frozen dev identity: {label}")
                    if missing_inference is None:
                        missing_inference = Inference(docs, rel2id, missing_device)
                    started = time.perf_counter()
                    margins = missing_inference.margins(checkpoint)
                    np.save(target, margins, allow_pickle=False)
                    save_json(sidecar, identity)
                    print(f"Sealed missing cache {label}: {time.perf_counter() - started:.2f}s", flush=True)
                source = short_path(target)
        if margins is not None:
            if not np.isfinite(margins).all():
                raise ValueError(f"Non-finite sealed margins for {label}")
            scores, hits = candidates.top(margins)
        rows = {}
        for rule, offset in offsets.items():
            if offset is None:
                split, policy = rule.split("/")
                floor = thresholds[split]["models"][label]["floor_checkpoint"][policy]
                rows[rule] = {"status": "missing_matched_budget_baseline" if floor is None
                              else "no_eligible_dev_threshold"}
                continue
            if rule in cached_counts:
                counts = cached_counts[rule]
                row_source = archived_source
            elif margins is not None:
                counts = candidates.counts_at(scores, hits, offset)
                row_source = source
            else:
                rows[rule] = {"status": "missing_sealed_margins", "delta": offset}
                continue
            rows[rule] = {
                "delta": offset, "test": metrics(*counts.sum(axis=0), candidates.gold),
                "counts_by_doc": counts.tolist(), "source": row_source,
            }
        count_parity = None
        if cached_counts and margins is not None:
            natural_from_margins = candidates.counts_at(scores, hits, 0.0)
            count_parity = bool(np.array_equal(natural_from_margins, cached_counts["natural"]))
        models[label] = {"checkpoint_sha256": checkpoint_sha, "rules": rows,
                         "natural_archive_margin_count_parity": count_parity}
        print(f"Scored {label}", flush=True)
    rng = np.random.default_rng(0)
    frequencies = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), N_DRAWS)
    per_seed, mean = contrasts(models, frequencies, candidates.gold_by_doc)
    result = {
        "sealed_sha256": test_sha, "doc_count": len(docs),
        "doc_titles_in_order": [doc["title"] for doc in docs],
        "gold_counts_by_doc": candidates.gold_by_doc.tolist(), "cap": CAP,
        "threshold_operator": ">", "frozen_threshold_sha256": frozen_hashes,
        "reused_original_margin_caches": sum(
            any(row.get("source", "").startswith(short_path(SEALED_CACHE) + "/")
                for row in model["rules"].values())
            for model in models.values()
        ),
        "models": models, "bootstrap": {"resamples": N_DRAWS, "seed": 0,
            "p_boot": "min(1, 2 * min(Pr(D <= 0), Pr(D >= 0)))",
            "per_seed": per_seed, "mean_of_seeds_shared_doc_draws": mean},
    }
    save_json(OUTPUT / "sealed_results.json", result)
    write_report(result, thresholds)


def test_row(row):
    if "test" not in row:
        return "—"
    return " / ".join(f"{100 * row['test'][k]:.4f}" for k in ("precision", "recall", "f1"))


def contrast_cell(row):
    if "delta_f1" not in row:
        return "—"
    low, high = (100 * x for x in row["ci95"])
    return f"{100 * row['delta_f1']:+.4f} [{low:+.4f}, {high:+.4f}], {row['p_boot']:.4f}"


def write_report(result, thresholds):
    paid = thresholds[PAID]["timing"]
    n_cached = result["reused_original_margin_caches"]
    unavailable = [
        (label, rule) for label, model in result["models"].items()
        for rule, row in model["rules"].items() if row.get("status") == "missing_sealed_margins"
    ]
    previous_predictions = {
        label for label, model in result["models"].items()
        if any(row.get("source", "").endswith("test_predictions.json") for row in model["rules"].values())
    }
    lines = [
        "# Experiment 2a · Prospective threshold calibration", "",
        "All eight named RoBERTa-large checkpoint families were included at both seeds, for 16 checkpoints. "
        "The paid split contains 29 revised holdout documents from the audit_split_dev manifest. "
        "The 499-document public Re-DocRED development split is a secondary diagnostic. "
        "Each available split's offset file was frozen before the sealed scoring pass.", "",
        f"Paid-dev inference and checkpoint loading took {paid['sum_checkpoint_inference_seconds']:.2f}s "
        f"summed over checkpoints. The full margin stage took {paid['margin_stage_wall_seconds']:.2f}s.", "",
        "The decoder retains the four largest relation margins per pair and predicts only margins strictly greater than δ. "
        "The dev sweep enumerated all tied score prefixes, using the representable float32 offset closest to zero for each "
        "prediction set. F1 ties use the smallest absolute offset. Precision matching maximizes recall at or above the "
        "seed- and budget-matched anchor's natural dev precision, breaking ties by higher precision, then smaller absolute "
        "offset. The oracle checkpoints supply the 100% budget anchors. The 5% arms use the same-seed 10% ATLoss FT "
        "as a cross-budget reference for the alternative floor and its test contrast.", "",
        f"The 500-document test source passed SHA-256 verification ({result['sealed_sha256']}). "
        "Test bootstrap draws sample documents with replacement, share the draw across checkpoints and seeds, "
        "and keep all offsets fixed. Intervals are the 2.5th and 97.5th percentiles of 10,000 paired draws (seed 0). "
        "Two-sided bootstrap tails include ties. A displayed p_boot of 0.0000 means no draws reached the smaller tail. "
        "Intervals condition on the fitted offsets and checkpoint seeds.", "",
        "The previous sealed-test sweep was exploratory. This rerun establishes dev-only offset selection for "
        "the listed frozen checkpoints on the same test corpus.", "",
        "Before freezing offsets, the cache inventory loaded an archived α=6.0 test prediction file and inspected "
        "one prediction to check its format. "
        "The threshold-selection process consumed only development inputs and did not open the archived predictions. "
        "The sealed gold documents were opened by the scoring process after freezing the offsets.", "",
        f"Sealed scoring reused {n_cached} existing raw margin caches. "
        f"Archived natural predictions served {len(previous_predictions)} checkpoints. "
        "When an archived sigmoid score cannot resolve an offset, the rule requires full margins.", "",
    ]
    if unavailable:
        missing = ", ".join(f"{label.removeprefix('roberta_')} ({rule})" for label, rule in unavailable)
        lines.extend([f"These sealed rules lacked sufficient cached margins. {missing}.", ""])
    if PUBLIC in thresholds:
        device = ", ".join(thresholds[PUBLIC].get("inference_devices", []))
        lines.extend([f"The public-dev margin extraction used {device}. "
                      "Differences between the two dev protocols reflect both split size and document composition.", ""])
    bootstrap = result["bootstrap"]
    headline = [
        row for row in bootstrap["mean_of_seeds_shared_doc_draws"]
        if row["model"] == "roberta_b10_soft_atgl_paired_a8.0"
        and row["baseline_rule"] == "natural"
    ]
    lines.extend(["## 10% Paired Soft-ATGL (α=8.0)", "",
                  "F1 differences against natural baselines are means over the two seeds, in points.", "",
                  "| Rule | Hard-ATGL ΔF1 [95% CI], p | ATLoss FT ΔF1 [95% CI], p |",
                  "|---|---:|---:|"])
    for rule in dict.fromkeys(row["rule"] for row in headline):
        cells = [contrast_cell(row) for row in headline if row["rule"] == rule]
        lines.append(f"| {rule} | " + " | ".join(cells) + " |")
    lines.append("")
    for block, heading in (("natural", "Natural offset"), (PAID, "29-doc paid dev"),
                           (PUBLIC, "499-doc public dev diagnostic")):
        lines.extend([f"## {heading}", ""])
        if block != "natural" and block not in thresholds:
            lines.extend(["Pending margin extraction and offset selection.", ""])
            continue
        rules = ["natural"] if block == "natural" else [
            f"{block}/delta_dev_f1", f"{block}/delta_dev_pmatch", f"{block}/delta_dev_pmatch_atloss",
        ]
        lines.extend([
            "Each cell gives test precision / recall / F1 (%). A dash indicates an unavailable result.", "",
            "| Checkpoint | " + " | ".join(rule.split("/")[-1] for rule in rules) + " |",
            "|---|" + "---:|" * len(rules),
        ])
        for label, model in result["models"].items():
            lines.append("| " + label.removeprefix("roberta_") + " | "
                         + " | ".join(test_row(model["rules"][r]) for r in rules) + " |")
        lines.append("")
    lines.extend([
        "## Paired bootstrap contrasts", "",
        "The table reports F1-point differences, 95% CIs and raw two-sided p_boot. "
        "Anchor columns use each comparator's natural offset. The JSON also includes "
        "comparisons in which both checkpoints use the same calibration rule.", "",
        "| Paired Soft-ATGL | Rule | Hard-ATGL ΔF1 [95% CI], p | ATLoss FT ΔF1 [95% CI], p |",
        "|---|---|---:|---:|",
    ])
    table = {}
    for collection in ("per_seed", "mean_of_seeds_shared_doc_draws"):
        for row in bootstrap[collection]:
            if row["baseline_rule"] != "natural":
                continue
            label = row["model"].removeprefix("roberta_")
            if collection != "per_seed":
                label += " (mean)"
            table.setdefault((label, row["rule"]), {})[row["baseline_name"]] = contrast_cell(row)
    for (label, rule), cells in table.items():
        lines.append(f"| {label} | {rule} | {cells.get('Hard-ATGL', '—')} | {cells.get('ATLoss FT', '—')} |")
    lines.extend(["", "The JSON records frozen offsets, exact metric counts, per-document counts, "
                  "checkpoint identities and score sources.", ""])
    (OUTPUT / REPORT.name).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(PAID, PUBLIC, "sealed"))
    parser.add_argument("--public-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--missing-sealed-device", choices=("cpu", "cuda"))
    parser.add_argument("--confirm-frozen-unseal", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--select-from-dev-cache", action="store_true")
    args = parser.parse_args()
    keys = ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    if tuple(os.environ.get(key) for key in keys) != ("0", "1", "1"):
        parser.error("Require CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1")
    if args.stage == "sealed":
        if not args.confirm_frozen_unseal:
            parser.error("Sealed scoring requires --confirm-frozen-unseal")
        score_sealed(args.missing_sealed_device, args.allow_partial)
    elif args.select_from_dev_cache:
        docs, rel2id, inputs = dev_inputs(args.stage)
        cached = {
            label: read_json(OUTPUT / args.stage / f"{label}.json")
            for label in checkpoints()
        }
        if any(record["inputs"] != inputs for record in cached.values()):
            raise ValueError("Cached dev margins differ from current source identities")
        previous = read_json(OUTPUT / f"{args.stage}_thresholds.json")
        select_offsets(args.stage, Candidates(docs, rel2id), inputs, cached,
                       previous["timing"]["margin_stage_wall_seconds"])
    else:
        infer_dev(args.stage, "cuda" if args.stage == PAID else args.public_device)


if __name__ == "__main__":
    main()
