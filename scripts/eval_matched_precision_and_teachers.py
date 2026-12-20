#!/usr/bin/env python3
"""Frozen sealed-test margin, teacher-ensemble, and paired contrast analysis."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_final_sealed_eval import ROOT, load_frozen_model

RUNS = ROOT / "runs"
OUTPUT = RUNS / "final_sealed_test_matched_ablations"
TRAINING = RUNS / "phase2_matched_ablations"
SEEDS = (1337, 2027)
SOFT = "soft_atgl_paired_a8.0"
HARD = "finetune_atgl_a16.5"
CAP = 4
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def model_specs():
    specs = {}
    for seed in SEEDS:
        for budget, arms in (
            ("b10", (SOFT, HARD, "finetune")),
            ("b05", (SOFT, HARD)),
            ("b100", ("oracle_atloss", "oracle_atgl")),
        ):
            for arm in arms:
                directory = f"{budget}_{arm}" if budget != "b100" else {
                    "oracle_atloss": "atlop_oracle", "oracle_atgl": "atlop_oracle_atgl",
                }[arm]
                label = f"roberta_{budget}_{arm}_s{seed}"
                specs[label] = RUNS / "phase1_roberta_large" / f"s{seed}" / directory / "best.pt"
        for arm in (SOFT, HARD, "finetune_atgl_a8.0", "finetune"):
            phase = "phase0_bert_base_b10" if arm == "finetune" else "phase0_atgl_controls"
            specs[f"bert_b10_{arm}_s{seed}"] = RUNS / phase / f"s{seed}" / arm / "best.pt"
    return specs


def teacher_specs():
    return {
        f"{tag}_b10_teacher_s{seed}": [
            RUNS / "audit_imputer" / f"{backbone}_s{seed}" / f"audit_split_dev_b0.1_a{seed}"
            / "folds" / f"fold_{fold}" / "best.pt" for fold in range(5)
        ]
        for tag, backbone in (("bert", "bert-base-cased"), ("roberta", "roberta-large"))
        for seed in SEEDS
    }


def sealed_inputs():
    from src.data import load_rel2id
    from src.train import file_digest, read_json

    data = ROOT / "data/processed"
    meta = read_json(data / "test_sealed_meta.json")
    source = ROOT / "data/raw/redocred/test_revised.json"
    if file_digest(source) != meta["sha256"]:
        raise ValueError("Sealed Re-DocRED test SHA-256 differs from manifest")
    docs = read_json(source)
    if len(docs) != meta["doc_count"] or len({doc["title"] for doc in docs}) != len(docs):
        raise ValueError("Unexpected sealed-test document count or duplicate titles")
    return docs, load_rel2id(data / "rel2id.json"), meta["sha256"]


def cache_margins(checkpoint, label, docs, rel2id, gold_hash, encoded):
    import torch
    from src.train import dataset, file_digest, forward, microbatch, save_json

    directory = OUTPUT / "margins"
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / f"{label}.npy"
    metadata = target.with_suffix(".json")
    digest = file_digest(checkpoint)
    provenance = {"checkpoint": str(checkpoint.relative_to(ROOT)),
                  "checkpoint_sha256": digest, "sealed_sha256": gold_hash,
                  "inference": "float32", "pair_order": "canonical_pairs"}
    fold_manifest = checkpoint.parent / "cache_manifest.json"
    fold_record = read_json(fold_manifest) if fold_manifest.is_file() else None
    if fold_record is not None:
        expected = fold_record.get("checkpoint_sha256")
        if expected is not None and digest != expected:
            raise ValueError(f"Teacher checkpoint differs from its fold cache manifest: {checkpoint}")
    if target.is_file() and metadata.is_file() and json.loads(metadata.read_text()) == provenance:
        return target
    print(f"Inferring {label} from {checkpoint.relative_to(ROOT)}", flush=True)
    model, tokenizer, args, cfg = load_frozen_model(checkpoint, rel2id, "cuda", False)
    if args.max_pred_per_pair != CAP:
        raise ValueError(f"Unexpected pair cap for {checkpoint}")
    if fold_record is not None:
        fold = fold_record["provenance"]
        if (checkpoint.parent.name != f"fold_{fold['fold']}"
                or cfg["init_checkpoint_sha256"] != fold["settings"]["init_checkpoint_sha256"]
                or set(map(str, cfg["audited_ids"])) != set(fold["source_pi_audit"])):
            raise ValueError(f"Teacher training inputs differ from fold provenance: {checkpoint}")
    model.eval()
    tokenizer_key = (args.model_name_or_path, args.max_seq_length)
    if tokenizer_key not in encoded:
        data = dataset(docs, tokenizer, rel2id, args, "rev")
        inputs = ("input_ids", "attention_mask", "hts", "entity_pos", "num_pairs")
        encoded[tokenizer_key] = [
            {k: batch[k] for k in inputs} for index in range(len(data))
            for batch in (microbatch(data, index),)
        ]
    total_pairs = sum(len(doc["vertexSet"]) * (len(doc["vertexSet"]) - 1) for doc in docs)
    temporary = target.with_suffix(".partial.npy")
    result = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(total_pairs, len(rel2id) - 1),
    )
    offset = 0
    with torch.inference_mode():
        for index, batch in enumerate(encoded[tokenizer_key]):
            logits = forward(model, batch, args, bf16=False)["logits"].float()
            margins = (logits[:, 1:] - logits[:, :1]).cpu().numpy()
            if not np.isfinite(margins).all():
                raise ValueError(f"Non-finite margin in {label}, document {index}")
            result[offset:offset + len(margins)] = margins
            offset += len(margins)
    if offset != total_pairs:
        raise ValueError(f"Unexpected candidate count in {label}")
    result.flush()
    del result, model
    temporary.replace(target)
    save_json(metadata, provenance)
    print(f"Cached {offset:,} pairs for {label}", flush=True)
    return target


def infer(mode, docs, rel2id, gold_hash, seed=None, backbone=None):
    encoded = {}
    def selected(label):
        return (seed is None or label.endswith(f"_s{seed}")) and (
            backbone is None or label.startswith(f"{backbone}_")
        )

    if mode == "ranking":
        for label, checkpoint in model_specs().items():
            if not selected(label):
                continue
            if checkpoint.is_file():
                cache_margins(checkpoint, label, docs, rel2id, gold_hash, encoded)
            else:
                print(f"Missing {label}: {checkpoint}", flush=True)
    else:
        for label, checkpoints in teacher_specs().items():
            if not selected(label):
                continue
            missing = [str(p) for p in checkpoints if not p.is_file()]
            if missing:
                print(f"Missing {label} folds: {missing}", flush=True)
                continue
            for fold, checkpoint in enumerate(checkpoints):
                cache_margins(checkpoint, f"{label}_fold{fold}", docs, rel2id, gold_hash, encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(
        "inventory", "train", "sealed", "ranking", "teachers", "analyze",
        "analyze-ranking", "analyze-teachers",
    ))
    parser.add_argument("--confirm-frozen-unseal", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--backbone", choices=("bert", "roberta"))
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("HF_HUB_OFFLINE"),
        os.environ.get("TRANSFORMERS_OFFLINE")) != ("0", "1", "1"):
        parser.error("Require CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1")
    if args.mode in ("inventory", "train"):
        inventory(train=args.mode == "train", chosen_seed=args.seed)
        return
    if not args.confirm_frozen_unseal:
        parser.error("Sealed test access requires --confirm-frozen-unseal")
    docs, rel2id, gold_hash = sealed_inputs()
    if args.mode.startswith("analyze"):
        analyze(docs, rel2id, gold_hash, args.mode.partition("-")[2] or "all")
    elif args.mode == "sealed":
        sealed_ablations(docs, rel2id)
    else:
        infer(args.mode, docs, rel2id, gold_hash, args.seed, args.backbone)


def metrics(tp, predicted, gold):
    return {
        "precision": float(tp / max(predicted, 1)),
        "recall": float(tp / max(gold, 1)),
        "f1": float(2 * tp / max(predicted + gold, 1)),
        "true_positives": int(tp), "predictions": int(predicted), "gold": int(gold),
    }


class SealedCandidates:
    def __init__(self, docs, rel2id):
        from src.data import canonical_pairs

        self.docs = docs
        self.relations = {index: name for name, index in rel2id.items()}
        self.pairs = [canonical_pairs(len(doc["vertexSet"])) for doc in docs]
        self.pair_docs = np.repeat(np.arange(len(docs), dtype=np.int32), list(map(len, self.pairs)))
        self.truth = np.zeros((len(self.pair_docs), len(rel2id) - 1), dtype=bool)
        self.gold_sets = []
        self.offsets = np.r_[0, np.cumsum(list(map(len, self.pairs)))]
        for index, doc in enumerate(docs):
            gold = {(lbl["h"], lbl["t"], lbl["r"]) for lbl in doc["labels"]}
            self.gold_sets.append(gold)
            pair_index = {pair: row for row, pair in enumerate(self.pairs[index])}
            for h, t, rel in gold:
                self.truth[self.offsets[index] + pair_index[h, t], rel2id[rel] - 1] = True
        self.gold_by_doc = np.asarray(list(map(len, self.gold_sets)), dtype=np.int32)
        self.gold = int(self.gold_by_doc.sum())
        self.doc_index = {doc["title"]: index for index, doc in enumerate(docs)}

    def counts(self, predictions):
        keys = [set() for _ in self.docs]
        for pred in predictions:
            index = self.doc_index[pred["title"]]
            keys[index].add((pred["h_idx"], pred["t_idx"], pred["r"]))
        return np.asarray(
            [(len(p & g), len(p)) for p, g in zip(keys, self.gold_sets)], dtype=np.int32,
        )

    def predictions(self, top_indices, scores, delta):
        predictions = []
        for row, slot in zip(*np.nonzero(scores > delta)):
            index = self.pair_docs[row]
            h, t = self.pairs[index][row - self.offsets[index]]
            relation = self.relations[1 + int(top_indices[row, slot])]
            predictions.append({
                "title": self.docs[index]["title"], "h_idx": h, "t_idx": t,
                "r": relation, "margin": float(scores[row, slot]),
            })
        return predictions


def top_four(margins):
    import torch

    scores, relations = [], []
    with torch.inference_mode():
        for start in range(0, len(margins), 4096):
            values = np.array(margins[start:start + 4096])
            best = torch.from_numpy(values).to("cuda").topk(CAP, dim=-1)
            scores.append(best.values.cpu().numpy())
            relations.append(best.indices.cpu().numpy())
    return np.concatenate(scores), np.concatenate(relations)


def thresholds(scores):
    return np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]


class PrecisionSweep:
    def __init__(self, margins, candidates):
        if margins.shape != candidates.truth.shape:
            raise ValueError("Cached margin matrix does not match the sealed candidate space")
        self.margins = margins
        self.candidates = candidates
        self.scores, self.relations = top_four(margins)
        top_truth = np.take_along_axis(candidates.truth, self.relations, axis=1).ravel()
        order = np.argsort(-self.scores.ravel(), kind="stable")
        self.sorted_scores = self.scores.ravel()[order]
        self.sorted_hits = top_truth[order]
        self.sorted_docs = candidates.pair_docs[order // CAP]
        self.ends = thresholds(self.sorted_scores)
        self.tp = np.cumsum(self.sorted_hits)[self.ends]
        self.predicted = self.ends + 1
        self.precision = self.tp / self.predicted

    def cap_usage(self, delta):
        above_per_pair = np.empty(len(self.margins), dtype=np.uint8)
        for start in range(0, len(self.margins), 4096):
            block = self.margins[start:start + 4096]
            above_per_pair[start:start + len(block)] = (block > delta).sum(axis=1)
        above = int(above_per_pair.sum())
        active_pairs = int(np.count_nonzero(above_per_pair))
        binding_pairs = int(np.count_nonzero(above_per_pair > CAP))
        clipped = above - int(np.minimum(above_per_pair, CAP).sum())
        return {"candidate_pairs": len(above_per_pair), "active_pairs": active_pairs,
                "binding_pairs": binding_pairs, "above_threshold_predictions": above,
                "clipped_predictions": clipped, "clipped_fraction": clipped / max(above, 1),
                "binding_fraction_active_pairs": binding_pairs / max(active_pairs, 1),
                "binding_fraction_all_pairs": binding_pairs / len(above_per_pair)}

    def natural(self):
        return self.at_delta(0.0)

    def at_delta(self, delta):
        count = int(np.searchsorted(-self.sorted_scores, -delta, side="left"))
        idx = np.searchsorted(self.predicted, count)
        tp = self.tp[idx] if count else 0
        return {"delta": delta, **metrics(tp, count, self.candidates.gold),
                "cap": self.cap_usage(delta)}

    def point(self, index):
        included = self.sorted_scores[self.ends[index]]
        delta = float(np.nextafter(included, np.float32(-np.inf)))
        return {"delta": delta, **metrics(self.tp[index], self.predicted[index], self.candidates.gold),
                "cap": self.cap_usage(delta)}

    def matched(self, target):
        valid = np.flatnonzero(self.precision >= target)
        if not len(valid):
            return None
        return self.point(valid[np.argmax(self.tp[valid])])

    def ranking(self):
        gold = self.candidates.gold
        recall = self.tp / gold
        recall_increments = np.diff(recall, prepend=0)
        best = np.argmax(2 * self.tp / (self.predicted + gold))
        return {
            "auprc_average_precision": float(recall_increments @ self.precision),
            "auprc_trapezoid_on_attainable_recall": float(
                recall_increments @ ((self.precision + np.r_[1, self.precision[:-1]]) / 2)
            ),
            "max_attainable_recall": float(recall[-1]),
            "oracle": self.point(best),
            "natural": self.natural(),
        }

    def bootstrap_matched(self, frequencies, gold, targets):
        """Re-sweep exact tied score prefixes with document multiplicities in each draw."""
        import torch

        n_draws = len(frequencies)
        targets = np.broadcast_to(targets, (n_draws, np.shape(targets)[-1]))
        min_target = targets.min(axis=1)
        if np.any(min_target <= 0):
            raise ValueError("Matched precision floors must be positive")
        weights = torch.as_tensor(frequencies, device="cuda")
        doc_ids = torch.as_tensor(self.sorted_docs, dtype=torch.long, device="cuda")
        true_label = torch.as_tensor(self.sorted_hits, device="cuda")
        endpoints = torch.as_tensor(self.ends, device="cuda")
        gold_gpu = torch.as_tensor(gold, device="cuda", dtype=torch.float64)
        floors = torch.tensor(targets, device="cuda")
        min_floor = torch.as_tensor(min_target, device="cuda")
        tp = torch.zeros(targets.shape, dtype=torch.int32, device="cuda")
        pred = torch.zeros_like(tp)
        for start in range(0, n_draws, 128):
            batch = slice(start, min(start + 128, n_draws))
            limit = min(24_576, len(self.sorted_docs))
            while True:
                counts = weights[batch].index_select(1, doc_ids[:limit]).to(torch.int32)
                true_counts = counts * true_label[:limit]
                # All remaining gold hits would still miss the floor after this many FPs.
                negative = (counts - true_counts).sum(dim=1, dtype=torch.int32)
                max_precision = gold_gpu[batch] / (gold_gpu[batch] + negative).clamp_min(1)
                if limit == len(self.sorted_docs) or torch.all(max_precision < min_floor[batch]):
                    break
                limit = min(2 * limit, len(self.sorted_docs))
            ends = endpoints[:np.searchsorted(self.ends, limit)]
            predicted = counts.cumsum(1, dtype=torch.int32).index_select(1, ends)
            hits = true_counts.cumsum(1, dtype=torch.int32).index_select(1, ends)
            precision = hits.to(torch.float64) / predicted.clamp_min(1)
            rows = torch.arange(len(counts), device="cuda")
            for col, floor in enumerate(floors[batch].T):
                eligible = (predicted > 0) & (precision >= floor[:, None])
                index = torch.where(eligible, hits, -1).argmax(dim=1)
                exists = eligible[rows, index]
                tp[batch, col] = torch.where(exists, hits[rows, index], 0)
                pred[batch, col] = torch.where(exists, predicted[rows, index], 0)
        tp, pred = tp.cpu().numpy(), pred.cpu().numpy()
        gold = gold[:, None]
        return {"recall": np.where(pred > 0, tp / np.maximum(gold, 1), np.nan),
                "f1": np.where(pred > 0, 2 * tp / np.maximum(pred + gold, 1), np.nan)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cached_model(label, checkpoint, gold_hash):
    from src.train import file_digest

    path = OUTPUT / "margins" / f"{label}.npy"
    metadata = path.with_suffix(".json")
    if not path.is_file() or not metadata.is_file():
        return None
    record = read_json(metadata)
    if (record["sealed_sha256"] != gold_hash or record["checkpoint_sha256"] != file_digest(checkpoint)):
        raise ValueError(f"Cached margins have different source provenance: {label}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def archived_predictions(path, docs):
    from src.train import digest

    directory = path / "redocred_test"
    observed = read_json(directory / "metrics.json")
    if observed["eval_split"] != "test_sealed" or observed["gold_sha256"] != digest(docs):
        raise ValueError(f"Archived test predictions have a different gold identity: {path}")
    return read_json(directory / "test_predictions.json"), observed


def boot_counts(counts, frequencies, gold_draws):
    resampled = frequencies.astype(np.float32) @ counts.astype(np.float32)
    hits, predicted = resampled.T.astype(np.float64)
    return {"f1": 2 * hits / np.maximum(predicted + gold_draws, 1),
            "recall": hits / np.maximum(gold_draws, 1),
            "precision": hits / np.maximum(predicted, 1)}


def contrast(model, comparator, boot_model, boot_comparator):
    if model is None or comparator is None:
        return None
    result = {}
    for key in ("f1", "recall"):
        deltas = boot_model[key] - boot_comparator[key]
        finite = deltas[np.isfinite(deltas)]
        result[key] = {
            "delta": model[key] - comparator[key], "eligible_resamples": int(len(finite)),
            "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
        }
    return result


def average_contrast(seed_contrasts):
    result = {}
    for key in ("f1", "recall"):
        differences = np.mean([draws[key] for _, draws in seed_contrasts], axis=0)
        finite = differences[np.isfinite(differences)]
        result[key] = {
            "delta": float(np.mean([pair[key]["delta"] for pair, _ in seed_contrasts])),
            "eligible_resamples": int(len(finite)),
            "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
        }
    return result


def mean_draws(a, b):
    return {metric: a[metric] - b[metric] for metric in ("f1", "recall")}


def evaluate_teacher(label, checkpoints, candidates, frequencies, gold_draws, gold_hash):
    from src.train import save_json

    folds = [
        cached_model(f"{label}_fold{i}", path, gold_hash)
        for i, path in enumerate(checkpoints)
    ]
    if any(fold is None for fold in folds):
        return None
    print(f"Analyzing {label}", flush=True)
    # Sum the original float32 margins in float64 before the ensemble decision.
    margin_sum = np.zeros_like(folds[0], dtype=np.float64)
    for fold in folds:
        margin_sum += fold
    margin_sum /= len(folds)
    scores, indices = top_four(margin_sum)
    teacher_preds = candidates.predictions(indices, scores, 0.0)
    teacher_counts = candidates.counts(teacher_preds)
    teacher = metrics(*teacher_counts.sum(axis=0), candidates.gold)
    tag, seed = label.split("_")[0], label.split("_")[-1]
    ref_label = f"{tag}_b10_{SOFT}_{seed}"
    ref, observed = archived_predictions(RUNS / "final_sealed_test" / ref_label, candidates.docs)
    ref_counts = candidates.counts(ref)
    soft = metrics(*ref_counts.sum(axis=0), candidates.gold)
    if not np.isclose(observed["f1"], soft["f1"], atol=1e-12, rtol=0):
        raise ValueError(f"Mismatched archived F1 for {ref_label}")
    soft_draws = boot_counts(ref_counts, frequencies, gold_draws)
    teacher_draws = boot_counts(teacher_counts, frequencies, gold_draws)
    comparison = contrast(soft, teacher, soft_draws, teacher_draws)
    directory = OUTPUT / "teachers" / label
    save_json(directory / "test_predictions.json", teacher_preds)
    entry = {
        "teacher_ensemble": teacher, "paired_soft": soft,
        "reference": ref_label, "difference_paired_soft_minus_teacher": comparison,
        "folds": [
            read_json(OUTPUT / "margins" / f"{label}_fold{i}.json")
            for i in range(len(folds))
        ],
    }
    save_json(directory / "metrics.json", entry)
    return entry, (comparison, mean_draws(soft_draws, teacher_draws))


def analyze_ranking(candidates, frequencies, gold_draws, gold_hash):
    from src.train import save_json

    ranking = {"models": {}, "groups": {}, "missing_checkpoints": {},
               "incomplete_inference": {}, "archived_natural_points": {}}
    sweeps = {}
    for label, checkpoint in model_specs().items():
        archived = RUNS / "final_sealed_test" / label
        if not archived.is_dir() and label.startswith("roberta_b100"):
            archived = RUNS / "final_sealed_test_roberta_s2027_oracle" / label
        cache = cached_model(label, checkpoint, gold_hash)
        if cache is None:
            category = "incomplete_inference" if checkpoint.is_file() else "missing_checkpoints"
            ranking[category][label] = str(checkpoint.relative_to(ROOT))
            if archived.is_dir():
                predictions, observed = archived_predictions(archived, candidates.docs)
                _, n_predictions = candidates.counts(predictions).sum(axis=0)
                pair_counts = Counter((p["title"], p["h_idx"], p["t_idx"]) for p in predictions)
                potential_bindings = sum(count == CAP for count in pair_counts.values())
                ranking["archived_natural_points"][label] = {
                    **{metric: observed[metric] for metric in ("precision", "recall", "f1")},
                    "predictions": int(n_predictions), "active_pairs": len(pair_counts),
                    "pairs_with_four_emissions": potential_bindings,
                    "clipped_predictions": 0 if potential_bindings == 0 else None,
                    "source": str(archived.relative_to(ROOT)),
                }
            continue
        print(f"Ranking {label}", flush=True)
        sweep = PrecisionSweep(cache, candidates)
        model = sweep.ranking()
        if archived.is_dir():
            archived_preds, archived_metrics = archived_predictions(archived, candidates.docs)
            actual = candidates.predictions(sweep.relations, sweep.scores, 0)
            fields = ("title", "h_idx", "t_idx", "r")
            actual_keys, archived_keys = (
                {tuple(p[field] for field in fields) for p in predictions}
                for predictions in (actual, archived_preds)
            )
            if actual_keys != archived_keys:
                raise ValueError(f"Natural-threshold triples differ from archived predictions: {label}")
            model["archived_checkpoint_sha256"] = archived_metrics["checkpoint_sha256"]
        model["provenance"] = read_json(OUTPUT / "margins" / f"{label}.json")
        if model.get("archived_checkpoint_sha256", model["provenance"]["checkpoint_sha256"]) != (
            model["provenance"]["checkpoint_sha256"]
        ):
            raise ValueError(f"Ranking checkpoint differs from archived model: {label}")
        sweeps[label] = sweep
        ranking["models"][label] = model

    floor_values = [0.75, 0.80, 0.82, 0.85]
    floor_names = ["P75", "P80", "P82", "P85"]
    means = {}
    for seed in SEEDS:
        for group in ("roberta_b10", "roberta_b05", "bert_b10"):
            label = f"{group}_s{seed}"
            ref_label = f"{group}_{HARD}_s{seed}"
            soft_label = f"{group}_{SOFT}_s{seed}"
            if ref_label not in sweeps:
                continue
            ref = sweeps[ref_label]
            hard_point = ranking["models"][ref_label]["natural"]
            hard_counts = candidates.counts(candidates.predictions(ref.relations, ref.scores, 0))
            hard_boot = boot_counts(hard_counts, frequencies, gold_draws)
            available = [name for name in sweeps if name.startswith(f"{group}_") and name.endswith(f"_s{seed}")]
            if group == "roberta_b05":
                # The requested FT comparator was trained at 10%, even in the 5% panel.
                available += [f"roberta_b10_finetune_s{seed}"]
            if group.startswith("roberta"):
                available += [f"roberta_b100_{arm}_s{seed}" for arm in ("oracle_atloss", "oracle_atgl")]
            names = floor_names + ["hard_natural_precision"]
            targets = floor_values + [hard_point["precision"]]
            target_draws = np.column_stack([np.full(len(frequencies), p) for p in floor_values]
                                           + [hard_boot["precision"]])
            group_results = {
                "hard_reference": ref_label,
                "targets": dict(zip(names, targets)),
                "matched_points": {}, "differences_paired_soft_minus_comparator": {},
            }
            ranking["groups"][label] = group_results
            all_draws = {}
            for name in available:
                if name not in sweeps:
                    continue
                print(f"Bootstrap {label} / {name}", flush=True)
                sweep = sweeps[name]
                group_results["matched_points"][name] = {
                    key: sweep.matched(p) for key, p in zip(names, targets)
                }
                resampled = sweep.bootstrap_matched(frequencies, gold_draws, target_draws)
                all_draws[name] = {
                    key: {m: v[:, i] for m, v in resampled.items()} for i, key in enumerate(names)
                }
            comparisons = group_results["differences_paired_soft_minus_comparator"]
            for name, points in group_results["matched_points"].items():
                if name == soft_label or soft_label not in all_draws:
                    continue
                comparisons[name] = {}
                for key in names:
                    a = group_results["matched_points"][soft_label][key]
                    b = points[key]
                    da, db = all_draws[soft_label][key], all_draws[name][key]
                    result = contrast(a, b, da, db)
                    comparisons[name][key] = result
                    if result is not None:
                        alias = name.removesuffix(f"_s{seed}")
                        means.setdefault((group, alias, key), []).append((result, mean_draws(da, db)))
            if soft_label in all_draws:
                key = "hard_natural_precision"
                point = group_results["matched_points"][soft_label][key]
                da = all_draws[soft_label][key]
                result = contrast(point, hard_point, da, hard_boot)
                comparisons["hard_at_delta_zero"] = {key: result}
                if result is not None:
                    means.setdefault((group, "hard_at_delta_zero", key), []).append(
                        (result, mean_draws(da, hard_boot))
                    )
    ranking["mean_seed_contrasts"] = {}
    for (group, competitor, target), pairs in means.items():
        if len(pairs) == len(SEEDS):
            ranking["mean_seed_contrasts"].setdefault(group, {}).setdefault(competitor, {})[target] = (
                average_contrast(pairs)
            )
    ranking["method"] = {
        "candidate_cap": CAP, "tie_policy": "equal margins enter in one step",
        "matched_point": "highest recall with precision >= floor, ties resolved by fewer predictions",
        "bootstrap": "re-sweep thresholds within each common document resample; natural Hard-ATGL "
                     "precision is recalculated within each draw; intervals use attainable draws",
        "n_resamples": N_RESAMPLES, "seed": BOOTSTRAP_SEED, "sealed_sha256": gold_hash,
        "documents": len(candidates.docs), "gold_triples": candidates.gold,
    }
    save_json(OUTPUT / "ranking_and_matched_precision.json", ranking)


def analyze(docs, rel2id, gold_hash, part="all"):
    from src.train import save_json

    candidates = SealedCandidates(docs, rel2id)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    frequencies = rng.multinomial(
        len(docs), np.full(len(docs), 1 / len(docs)), N_RESAMPLES,
    ).astype(np.int16)
    gold_draws = frequencies @ candidates.gold_by_doc
    if part in ("all", "teachers"):
        teachers = {"models": {}, "mean_seed_contrasts": {}, "incomplete_ensembles": [],
                    "n_resamples": N_RESAMPLES, "seed": BOOTSTRAP_SEED, "sealed_sha256": gold_hash}
        bootstrap = {}
        for label, checkpoints in teacher_specs().items():
            record = evaluate_teacher(label, checkpoints, candidates, frequencies, gold_draws, gold_hash)
            if record is None:
                teachers["incomplete_ensembles"].append(label)
                continue
            teachers["models"][label] = record[0]
            bootstrap.setdefault(label.split("_")[0], []).append(record[1])
        teachers["mean_seed_contrasts"] = {
            tag: average_contrast(pairs) for tag, pairs in bootstrap.items() if len(pairs) == len(SEEDS)
        }
        save_json(OUTPUT / "teacher_ensembles.json", teachers)
    if part in ("all", "ranking"):
        analyze_ranking(candidates, frequencies, gold_draws, gold_hash)


def ablation_specs():
    for batch in ("hard_atgl_sweep", "trained"):
        for seed in SEEDS:
            for method in (("finetune_atgl_a8.0", "finetune_atgl_a4.0")
                           if batch == "hard_atgl_sweep"
                           else ("nndr_atgl_a8.0_lg1.0", "soft_atloss_paired_lg1.0")):
                root = RUNS / "phase0_atgl_controls" if batch == "hard_atgl_sweep" else TRAINING
                checkpoint = root / f"s{seed}" / method / "best.pt"
                alpha = "4.0" if method.endswith("a4.0") else "8.0"
                yield batch, f"bert_b10_{method}_s{seed}", checkpoint, (
                    f"bert_b10_soft_atgl_paired_a{alpha}_s{seed}"
                )


def train_command(cfg, variant, directory):
    common = (
        "data_dir", "raw_dir", "runs_dir", "dev_track", "seed", "audit_seed", "budget",
        "model_tag", "model_name_or_path", "device", "max_seq_length", "epochs", "max_updates",
        "grad_accum", "encoder_lr", "head_lr", "weight_decay", "warmup_ratio", "grad_clip",
        "init_checkpoint", "imputer_dir", "audit_oversample", "neg_weight", "margin_core",
        "margin_tail", "ctrl_beta", "max_pred_per_pair", "lambda_g", "atgl_alpha",
    )
    command = [sys.executable, "scripts/run.py", "train"]
    for key in common:
        command.extend([f"--{key.replace('_', '-')}", str(cfg[key])])
    for key in ("bf16", "grad_checkpointing", "bounded_margin"):
        command.append(f"--{'' if cfg[key] else 'no-'}{key.replace('_', '-')}")
    for key in ("select_last", "defer_eval"):
        if cfg[key]:
            command.append(f"--{key.replace('_', '-')}")
    command += ["--variant", variant, "--output-dir", str(directory)]
    return command


def inventory(train=False, chosen_seed=None):
    from src.train import file_digest, save_json

    output = {"frozen_ablations": {}, "training": {}, "ranking": {}, "teachers": {}}
    for group, label, checkpoint, ref in ablation_specs():
        record = {"exists": checkpoint.is_file(), "path": str(checkpoint.relative_to(ROOT)),
                  "reference": ref}
        prior = checkpoint.parent / "dev_clean_499" / "metrics.json"
        if prior.is_file():
            record["expected_sha256"] = read_json(prior)["checkpoint_sha256"]
        output["frozen_ablations"].setdefault(group, {})[label] = record
    for label, ckpt in model_specs().items():
        entry = {"exists": ckpt.is_file(), "path": str(ckpt.relative_to(ROOT))}
        prior = RUNS / "final_sealed_test" / label / "redocred_test/metrics.json"
        if prior.is_file():
            prior = read_json(prior)
            entry.update(expected_sha256=prior["checkpoint_sha256"],
                         archived_natural_precision=prior["precision"])
        output["ranking"][label] = entry
    for label, paths in teacher_specs().items():
        output["teachers"][label] = [
            {"path": str(path.relative_to(ROOT)), "exists": path.is_file()} for path in paths
        ]

    runnable = []
    for seed in SEEDS:
        cfg_path = RUNS / "phase0_atgl_controls" / f"s{seed}" / SOFT / "config.json"
        cfg = read_json(cfg_path)
        warm = Path(cfg["init_checkpoint"])
        manifest = Path(cfg["imputer_dir"]) / "manifest.json"
        inputs = {}
        for key, path, expected in (
            ("warm_start", warm, cfg["init_checkpoint_sha256"]),
            ("imputer_manifest", manifest, cfg["imputer_manifest_sha256"]),
        ):
            found = file_digest(path) if path.is_file() else None
            inputs[key] = {"path": str(path.relative_to(ROOT)),
                           "expected_sha256": expected, "actual_sha256": found,
                           "matches": found == expected}
        comparisons = {}
        for method, variant in (("nndr_atgl_a8.0_lg1.0", "nndr_atgl"),
                                ("soft_atloss_paired_lg1.0", "soft_atloss_paired")):
            legacy = RUNS / "phase0_audit_dr" / f"s{seed}" / variant / "config.json"
            previous = read_json(legacy)
            differences = {
                key: {"paired_soft": cfg.get(key), "legacy_control": previous.get(key)}
                for key in sorted(cfg.keys() | previous.keys())
                if cfg.get(key) != previous.get(key)
            }
            directory = TRAINING / f"s{seed}" / method
            command = train_command(cfg, variant, directory)
            comparisons[method] = {
                "legacy_config": str(legacy.relative_to(ROOT)), "differences": differences,
                "command": command,
            }
            if all(record["matches"] for record in inputs.values()) and (
                chosen_seed is None or chosen_seed == seed
            ):
                runnable.append((variant, directory, command, cfg))
        output["training"][f"s{seed}"] = {
            "paired_soft_config": str(cfg_path.relative_to(ROOT)), "inputs": inputs,
            "arms": comparisons,
        }
    save_json(OUTPUT / "checkpoint_inventory.json", output)
    if train and not runnable:
        raise SystemExit("Exact warm-start or imputer inputs are unavailable. See checkpoint_inventory.json")
    if not train:
        return
    clamping = {}
    for variant, directory, command, cfg in runnable:
        if not all((directory / file).is_file() for file in ("best.pt", "metrics.json")):
            subprocess.run(command, cwd=ROOT, check=True)
        actual = read_json(directory / "config.json")
        differences = {k for k in actual.keys() | cfg.keys() if actual.get(k) != cfg.get(k)}
        if differences - {"variant", "output_dir"}:
            raise ValueError(f"Unexpected hyperparameter differences for {directory}: {differences}")
        if variant == "nndr_atgl":
            history = read_json(directory / "history.json")
            prior_updates = 0
            records = []
            for epoch in history:
                updates = epoch["updates"] - prior_updates
                clamped = round(updates * epoch["clamp_rate"])
                records.append({"epoch": epoch["epoch"], "clamped_updates": clamped,
                                "updates": updates, "clamp_fraction": epoch["clamp_rate"]})
                prior_updates = epoch["updates"]
                print(f"{directory}: epoch {epoch['epoch']} clamped {clamped}/{updates} "
                      f"({epoch['clamp_rate']!r})", flush=True)
            clamping[directory.parent.name] = records
    if clamping:
        path = OUTPUT / "trained" / "nndr_clamping.json"
        existing = read_json(path) if path.is_file() else {}
        save_json(path, {**existing, **clamping})


def sealed_ablations(docs, rel2id):
    from run_final_sealed_eval import align_re2_view, resolve_re2_views
    from src.train import file_digest, save_json

    for batch in ("hard_atgl_sweep", "trained"):
        base = OUTPUT / batch
        specs = [(label, checkpoint, ref) for sub, label, checkpoint, ref in ablation_specs()
                 if sub == batch and checkpoint.is_file()]
        if not specs:
            print(f"No available frozen checkpoints for {batch}", flush=True)
            continue
        if batch == "hard_atgl_sweep":
            for label, path, _ in specs:
                prior = read_json(path.parent / "dev_clean_499" / "metrics.json")
                if file_digest(path) != prior["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint differs from the archived identity: {label}")
        subprocess.run([
            sys.executable, "scripts/run_final_sealed_eval.py", "--confirm-frozen-unseal",
            "--device", "cuda", "--output-dir", str(base),
            "--n-resamples", str(N_RESAMPLES), "--seed", str(BOOTSTRAP_SEED), "--checkpoints",
            *(f"{label}={checkpoint}" for label, checkpoint, _ in specs),
        ], cwd=ROOT, check=True)
        views = {"redocred": docs}
        views.update({name: align_re2_view(docs, read_json(path), rel2id)[0]
                      for name, path in resolve_re2_views(None)})
        results = {"n_resamples": N_RESAMPLES, "seed": BOOTSTRAP_SEED, "views": {}}
        for view, gold in views.items():
            candidates = SealedCandidates(gold, rel2id)
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            frequencies = rng.multinomial(len(gold), np.full(len(gold), 1 / len(gold)), N_RESAMPLES)
            gold_draws = frequencies @ candidates.gold_by_doc
            grouped = {}
            per_seed = {}
            for label, _, ref in specs:
                directories = (RUNS / "final_sealed_test" / ref, base / label)
                predictions = [
                    archived_predictions(directory, docs)[0] if view == "redocred" else
                    read_json(directory / "re2docred" / view / "projected_predictions.json")
                    for directory in directories
                ]
                counts = [candidates.counts(preds) for preds in predictions]
                points = [metrics(*value.sum(axis=0), candidates.gold) for value in counts]
                draws = [boot_counts(value, frequencies, gold_draws) for value in counts]
                comparison = contrast(*points, *draws)
                per_seed[label] = {"paired_soft_reference": ref, **comparison}
                arm = label.rsplit("_s", 1)[0]
                grouped.setdefault(arm, []).append((comparison, mean_draws(*draws)))
            results["views"][view] = {
                "per_seed": per_seed,
                "mean_seed_contrasts": {
                    arm: average_contrast(pairs) for arm, pairs in grouped.items()
                    if len(pairs) == len(SEEDS)
                },
            }
        save_json(base / "paired_soft_contrasts.json", results)


if __name__ == "__main__":
    main()
