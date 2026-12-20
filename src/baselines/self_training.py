"""CAST class-adaptive sampling and LogicST sequential diagnosis."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

import numpy as np
import torch

from ..losses import decode_atlop


def cast_precision_recall(predictions, gold, pair_weights=None):
    """Calculate per-relation rates on permitted dev or OOF audited predictions.

    Inputs have a leading NA column. Optional weights repeat a document's
    inverse inclusion probability on each of its candidate pairs.
    """
    if predictions.shape != gold.shape or gold.ndim != 2 or gold.shape[1] < 2:
        raise ValueError("predictions and gold must have aligned NA + relation columns")
    predicted = predictions[:, 1:].bool()
    target = gold[:, 1:].to(device=predicted.device).bool()
    weights = torch.ones(len(gold), device=predicted.device, dtype=torch.float64)
    if pair_weights is not None:
        weights = torch.as_tensor(pair_weights, device=weights.device, dtype=weights.dtype)
        if weights.shape != (len(gold),) or not (weights.isfinite() & (weights > 0)).all():
            raise ValueError("pair weights must be positive and finite")
    tp = ((predicted & target) * weights[:, None]).sum(0)
    predicted_mass = (predicted * weights[:, None]).sum(0)
    target_mass = (target * weights[:, None]).sum(0)
    return (tp / predicted_mass.masked_fill(predicted_mass == 0, 1),
            tp / target_mass.masked_fill(target_mass == 0, 1))


def cast_sampling_rates(precision, recall, beta=1.0):
    """CAST Eq. 1. A zero exponent is the all-pseudo-labels control."""
    precision = torch.as_tensor(precision)
    recall = torch.as_tensor(recall, device=precision.device)
    if (precision.shape != recall.shape or precision.ndim != 1 or beta < 0 or
            not ((precision >= 0) & (precision <= 1) & (recall >= 0) & (recall <= 1)).all()):
        raise ValueError("precision and recall must be probability vectors and beta nonnegative")
    return (precision * (1 - recall)).pow(beta)


def _with_na(relations, dtype):
    return torch.cat((~relations.any(-1, keepdim=True), relations), dim=-1).to(dtype)


@torch.no_grad()
def cast_pseudo_labels(logits, visible_labels, precision, recall, *, beta=1.0,
                       audited=None, generator=None, max_pred_per_pair=4):
    """Sample additional relations from one fold's OOF teacher predictions.

    Pass revised labels as visible_labels for audited rows and mark those rows
    in audited. The caller supplies the fold-specific teacher and class rates.
    """
    if logits.shape != visible_labels.shape:
        raise ValueError("visible labels must align with logits")
    rates = cast_sampling_rates(precision, recall, beta).to(device=logits.device)
    if rates.shape != (logits.shape[1] - 1,):
        raise ValueError("CAST rates must have one entry per non-NA relation")
    predictions = decode_atlop(logits, logits.shape[1], max_pred_per_pair)[:, 1:].bool()
    visible = visible_labels.to(device=logits.device)[:, 1:].bool()
    candidates = predictions & ~visible
    if audited is not None:
        audited = torch.as_tensor(audited, dtype=torch.bool, device=logits.device)
        if audited.shape != (len(logits),):
            raise ValueError("audited must contain one flag per pair")
        candidates &= ~audited[:, None]
    random = torch.rand(logits.shape[0], rates.numel(), device=logits.device,
                        generator=generator)
    return _with_na(visible | (candidates & (random < rates)), visible_labels.dtype)


@dataclass(frozen=True)
class LogicRule:
    """A reverse-pair implication or a two-edge path implication.

    Relation IDs use the contract's one-based non-NA columns. Reverse rules
    are directional. An equivalence is represented by both mined directions.
    """
    kind: str
    antecedent: tuple[int, ...]
    consequent: int
    support: int
    confidence: float


def _fact_graph(facts):
    outgoing = defaultdict(list)
    by_pair = defaultdict(list)
    for head, tail, rel in facts:
        outgoing[head].append((tail, rel))
        by_pair[head, tail].append(rel)
    return outgoing, by_pair


def mine_logic_rules(visible_facts_by_doc, *, min_support=3, min_confidence=0.8):
    """Mine rules from per-document iterables of visible (head, tail, relation ID).

    Supply the permitted training folds only. Project records to visible facts
    first, choosing original labels or the paid revision for each document.
    Confidence is supported groundings divided by antecedent groundings.
    """
    if min_support < 1 or not 0 <= min_confidence <= 1:
        raise ValueError("require positive support and a confidence in [0, 1]")
    bodies, matches = Counter(), Counter()
    for document in visible_facts_by_doc:
        facts = set(document)
        if any(head == tail or rel < 1 for head, tail, rel in facts):
            raise ValueError("facts must use distinct entities and a non-NA relation ID")
        outgoing, by_pair = _fact_graph(facts)
        for head, middle, rel in facts:
            reverse = (rel,)
            bodies[reverse] += 1
            for target in by_pair.get((middle, head), ()):
                matches[reverse, target] += 1
            for tail, second_rel in outgoing.get(middle, ()):
                if tail == head:
                    continue
                composition = (rel, second_rel)
                bodies[composition] += 1
                for target in by_pair.get((head, tail), ()):
                    matches[composition, target] += 1

    rules = []
    for (body, consequent), support in sorted(matches.items()):
        confidence = support / bodies[body]
        if support >= min_support and confidence >= min_confidence:
            kind = ("composition" if len(body) == 2 else
                    "symmetric" if body[0] == consequent else "inverse")
            rules.append(LogicRule(kind, body, consequent, support, confidence))
    return tuple(rules)


@torch.no_grad()
def update_margin_bank(margin_bank, logits, update_weight=0.01):
    """Apply Eq. 6 using the caller's class-wise EMA update weight."""
    if len(logits):
        margins = (logits[:, 1:].float() - logits[:, :1].float()).mean(0)
        margin_bank.lerp_(margins.to(margin_bank), update_weight)
    return margin_bank


def logicst_diagnosis_score(probabilities, flip_to_positive, *, gamma=2.0, epoch=0):
    """LogicST Eq. 9 on just the predicates in a proposed diagnosis."""
    if gamma <= 0 or epoch < 0:
        raise ValueError("gamma must be positive and epoch nonnegative")
    p_true = torch.as_tensor(probabilities)
    additions = torch.as_tensor(flip_to_positive, device=p_true.device, dtype=torch.bool)
    if p_true.shape != additions.shape:
        raise ValueError("provide one target direction per flip probability")
    return torch.where(additions, p_true, 1 - p_true).prod() * (
        gamma ** (additions.sum().item() / (1 + epoch))
    )


@dataclass(frozen=True)
class LogicDiagnosis:
    labels: torch.Tensor
    flips: tuple[tuple[int, int], ...]
    unresolved_conflicts: int


@torch.no_grad()
def logicst_diagnose(logits, hts, visible_labels, rules, *, audited=False,
                     margin_bank=None, tau=0.0, gamma=2.0, epoch=0, beam_width=20,
                     max_flips=32):
    """Diagnose a document's TH pseudo-labels with best-first sequential search.

    Flip indices are (pair row, one-based relation column). Visible positives
    are fixed and audited documents return their exact labels. The search
    recomputes conflicts after flips, including newly enabled rule instances.
    If the beam or depth bound prevents a consistent diagnosis, return the best
    state seen and report its remaining conflicts.
    """
    if logits.shape != visible_labels.shape or logits.ndim != 2 or len(hts) != len(logits):
        raise ValueError("logits, visible labels and ordered pairs must align")
    if gamma <= 0 or epoch < 0 or beam_width < 1 or max_flips < 0:
        raise ValueError("invalid diagnosis reward or search limits")
    if audited:
        return LogicDiagnosis(visible_labels.clone(), (), 0)

    pairs = {tuple(pair): row for row, pair in enumerate(hts)}
    if len(pairs) != len(hts):
        raise ValueError("ordered entity pairs must be unique")
    rule_index = defaultdict(list)
    for rule in rules:
        relations = (*rule.antecedent, rule.consequent)
        expected = 2 if rule.kind == "composition" else 1
        if (rule.kind not in {"inverse", "symmetric", "composition"} or
                len(rule.antecedent) != expected or
                any(not 1 <= rel < logits.shape[1] for rel in relations)):
            raise ValueError("rule must use supported templates and relation IDs")
        rule_index[rule.antecedent].append(rule.consequent)

    visible = visible_labels.to(device=logits.device)[:, 1:].bool()
    margins = logits[:, 1:].float() - logits[:, :1].float()
    initial = (margins > 0) | visible
    locked = frozenset((row, col + 1) for row, col in visible.nonzero().tolist())
    positives = frozenset((row, col + 1) for row, col in initial.nonzero().tolist())
    adjusted = margins
    if margin_bank is not None:
        offset = torch.as_tensor(margin_bank, device=margins.device, dtype=margins.dtype)
        if offset.shape != (margins.shape[1],):
            raise ValueError("margin bank must have one entry per non-NA relation")
        adjusted = margins - tau * offset
    # Log factors avoid underflow during ranking. Their sum equals log Eq. 9.
    add_score = (-torch.nn.functional.softplus(-adjusted) + log(gamma) / (1 + epoch)).cpu().numpy()
    drop_score = (-torch.nn.functional.softplus(adjusted)).cpu().numpy()

    def conflicts(flips):
        state = positives ^ flips
        facts = {(hts[row][0], hts[row][1], rel) for row, rel in state}
        outgoing, _ = _fact_graph(facts)
        found = set()
        for row, rel in state:
            head, middle = hts[row]
            reverse = pairs.get((middle, head))
            if reverse is not None:
                for target in rule_index.get((rel,), ()):
                    head_fact = (reverse, target)
                    if head_fact not in state:
                        found.add(frozenset(((row, rel), head_fact)))
            for tail, second_rel in outgoing.get(middle, ()):
                last = pairs.get((head, tail))
                if last is None or tail == head:
                    continue
                for target in rule_index.get((rel, second_rel), ()):
                    head_fact = (last, target)
                    if head_fact not in state:
                        found.add(frozenset(((row, rel), (pairs[middle, tail], second_rel),
                                             head_fact)))
        return found

    def score(flips):
        return sum((drop_score if (row, rel) in positives else add_score)[row, rel - 1]
                   for row, rel in sorted(flips))

    def rank(flips):
        return -score(flips), tuple(sorted(flips))

    completed = set()
    beam = [frozenset()]
    best = beam[0]
    best_key = (float("inf"), rank(best))
    for depth in range(max_flips + 1):
        expanded = set()
        for flips in beam:
            violations = conflicts(flips)
            key = (len(violations), rank(flips))
            if key < best_key:
                best, best_key = flips, key
            if not violations:
                completed.add(flips)
                continue
            if depth == max_flips:
                continue
            options = [violation - locked - flips for violation in violations]
            if all(options):
                branch = min(options, key=lambda choices: (len(choices), sorted(choices)))
                expanded.update(flips | {predicate} for predicate in branch)
        beam = sorted((flips for flips in expanded
                       if not any(done <= flips for done in completed)), key=rank)[:beam_width]
        if not beam:
            break

    if completed:
        best = min(completed, key=rank)
    result = initial.clone()
    for row, rel in sorted(best):
        result[row, rel - 1] = ~result[row, rel - 1]
    return LogicDiagnosis(_with_na(result, visible_labels.dtype), tuple(sorted(best)),
                          len(conflicts(best)))
