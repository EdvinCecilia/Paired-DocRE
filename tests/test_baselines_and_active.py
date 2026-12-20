"""Paper equations, visibility boundaries and finite-population audit checks."""

import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.active_audit import (
    build_active_audit_manifests,
    doremi_top_n,
    score_document,
    score_documents,
    verify_ht_selection_bias,
)
from src.baselines.atgl import atgl_loss, dr_atgl_components
from src.baselines.p3m import (
    P3MHead,
    P3MModel,
    estimate_paired_priors,
    p3m_mixup_loss,
    p3m_pu_loss,
)
from src.baselines.self_training import (
    LogicRule,
    cast_precision_recall,
    cast_pseudo_labels,
    cast_sampling_rates,
    logicst_diagnose,
    logicst_diagnosis_score,
    mine_logic_rules,
    update_margin_bank,
)
from src.losses import dr_step_loss


def test_atgl_matches_global_softmax_value_and_gradient():
    logits = torch.tensor([[1., 2., -1.], [0., -3., 1.], [4., 4., 4.]],
                          dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[0., 1., 1.], [1., 0., 0.], [0., 0., 1.]])
    weights = torch.cat((torch.ones(3, 1), 3 * labels[:, 1:]), dim=1)
    expected = -(logits.log_softmax(-1) * weights).sum(-1)
    actual = atgl_loss(logits, labels, alpha=3, reduction="none")
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(atgl_loss(logits + 9, labels, alpha=3), expected.mean())
    torch.testing.assert_close(atgl_loss(logits, labels, alpha=3, reduction="sum"), expected.sum())
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                               torch.autograd.grad(expected.sum(), logits)[0])


def test_dr_atgl_soft_components_equal_exact_expected_loss_and_use_dual_stream():
    logits = torch.tensor([[0., 1., -2.], [1., 0., 0.]], requires_grad=True)
    probabilities = torch.tensor([[0.2, 0.7], [0.7, 0.3]], requires_grad=True)
    outcomes = [torch.tensor(z, dtype=torch.float32) for z in itertools.product((0, 1), repeat=2)]
    expected = sum(dr_atgl_components(logits, z.expand_as(probabilities)) *
                   torch.where(z.bool(), probabilities, 1 - probabilities).prod(-1)[:, None]
                   for z in outcomes)
    actual = dr_atgl_components(logits, probabilities)
    torch.testing.assert_close(actual, expected)
    hard = dr_atgl_components(logits, torch.stack(outcomes[1:3])).sum(-1)
    control = (actual * torch.tensor([0.2, 0.9])).sum(-1)
    estimates = [dr_step_loss(control, hard[i:i+1], control[i:i+1], torch.tensor([0.5]), 0.5)
                 for i in range(2)]
    torch.testing.assert_close(torch.stack(estimates).mean(), hard.mean())
    assert torch.autograd.grad(actual.sum(), probabilities, allow_unused=True)[0] is None
    extreme = torch.tensor([[1e4, -1e4, 0.]], dtype=torch.bfloat16, requires_grad=True)
    atgl = dr_atgl_components(extreme, torch.zeros(1, 2))
    atgl.sum().backward()
    assert torch.isfinite(atgl).all() and torch.isfinite(extreme.grad).all()


def test_p3m_prior_shift_matches_reference_and_reverses_negative_risk_gradient():
    logits = torch.tensor([[0., 0.9], [0.3, 0.4], [0.6, 0.1]],
                          dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[0, 1], [1, 0], [1, 0]])
    observed, clean = 0.1, 0.4
    unlab_prior = (clean - observed) / (1 - observed)
    margin = 10 * (logits[:, 1] - logits[:, 0])
    negative_risk = (1 - clean) / (1 - unlab_prior) * (
        F.softplus(margin[1:]).mean() - unlab_prior * F.softplus(margin[0]))
    assert negative_risk.item() < 0
    actual = p3m_pu_loss(logits, labels, [observed], [clean], gamma=0.7)
    expected = -0.7 * negative_risk
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                               torch.autograd.grad(expected, logits)[0])
    trusted = p3m_pu_loss(logits, labels, [observed], [clean], trusted=[True] * 3)
    torch.testing.assert_close(trusted, F.softplus(margin * torch.tensor([-1, 1, 1])).mean())
    torch.testing.assert_close(
        p3m_pu_loss(logits, labels, [observed], [clean], beta=-10.0),
        math.sqrt(clean * (1 - clean)) * F.softplus(-margin[0]) + negative_risk,
    )


def test_p3m_paired_priors_corrections_and_zero_budget_fallback():
    weak = {0: torch.tensor([[0, 1, 0], [1, 0, 0]]),
            1: torch.tensor([[1, 0, 0], [1, 0, 0]])}
    audited = {1: torch.tensor([[0, 1, 0], [0, 0, 1]])}
    obs, clean = estimate_paired_priors(weak, audited, {1: 0.5})
    torch.testing.assert_close(obs, torch.tensor([0.25, 0.0]))
    torch.testing.assert_close(clean, torch.tensor([0.75, 0.5]))
    torch.testing.assert_close(estimate_paired_priors(weak, {}, {})[1], 3 * obs)
    with pytest.raises(ValueError, match="positive pi"):
        estimate_paired_priors(weak, audited, {1: 0.0})


def test_p3m_cosine_head_and_na_prototype_mixup():
    head = P3MHead(5, 4, 3)
    features = torch.arange(1., 11.).reshape(2, 5).requires_grad_()
    pairs = F.normalize(head.pair_projection(features), dim=-1)
    prototypes = head.prototypes()
    logits = head(features)
    torch.testing.assert_close(logits, pairs @ prototypes.T)
    labels = torch.tensor([[0, 1, 1], [1, 0, 0]])
    lam = 0.3
    actual = p3m_mixup_loss(logits, labels, prototypes[0] @ prototypes.T, lam)
    mixed = (lam * pairs[0] + (1 - lam) * prototypes[0]) @ prototypes.T
    margin = 10 * (mixed[1:] - mixed[0])
    torch.testing.assert_close(actual, (lam * F.softplus(-margin) +
                                        (1 - lam) * F.softplus(margin)).sum())
    actual.backward()
    assert features.grad.norm() > 0
    assert head.relations.weight.grad[0].norm() > 0


def test_p3m_model_uses_second_dropout_view_and_backpropagates(tmp_path):
    from transformers import BertConfig, BertModel

    config = BertConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16)
    BertModel(config).save_pretrained(tmp_path)
    model = P3MModel(str(tmp_path), num_labels=3, emb_size=8, block_size=4,
                     grad_checkpointing=False)
    model.train()
    views = []
    with pytest.MonkeyPatch.context() as patch:
        original_forward = model.forward

        def collect_views(**inputs):
            result = original_forward(**inputs)
            views.append(result["logits"].detach())
            return result

        patch.setattr(model, "forward", collect_views)
        result = model.training_loss(
            {"input_ids": torch.tensor([[1, 3, 2, 5, 2]]),
             "attention_mask": torch.ones(1, 5, dtype=torch.long),
             "entity_pos": [[[(0, 1)], [(2, 3)]]], "hts": [[(0, 1), (1, 0)]]},
            torch.tensor([[0, 1, 0], [1, 0, 0]]), [0.1, 0.0], [0.3, 0.0],
        )
    assert len(views) == 2 and result["pair_counts"] == [2]
    result["loss"].backward()
    for parameter in (model.encoder.embeddings.word_embeddings.weight,
                      model.bilinear.pair_projection.weight, model.bilinear.relations.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0


def test_cast_weighted_class_rates_and_sampling():
    target = torch.tensor([[0, 1, 0], [0, 1, 0], [1, 0, 0]])
    predicted = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 1, 0]])
    precision, recall = cast_precision_recall(predicted, target, [2., 1., 4.])
    torch.testing.assert_close(precision, torch.tensor([1 / 3, 0], dtype=torch.float64))
    torch.testing.assert_close(recall, torch.tensor([2 / 3, 0], dtype=torch.float64))
    torch.testing.assert_close(cast_sampling_rates(precision, recall, 0.5), precision)
    torch.testing.assert_close(cast_sampling_rates(precision, recall, 0), torch.ones_like(recall))

    n = 2000
    logits = torch.tensor([[0., 2., 2.]]).repeat(n, 1)
    weak = torch.tensor([[1, 0, 0]]).repeat(n, 1)
    weak[-2] = torch.tensor([0, 0, 1])
    audited = torch.zeros(n, dtype=torch.bool)
    audited[-1] = True
    kwargs = {"beta": 1, "audited": audited}
    first = cast_pseudo_labels(logits, weak, [0.5, 1], [0.5, 1],
                               generator=torch.Generator().manual_seed(13), **kwargs)
    second = cast_pseudo_labels(logits, weak, [0.5, 1], [0.5, 1],
                                generator=torch.Generator().manual_seed(13), **kwargs)
    assert torch.equal(first, second)
    assert first[:-2, 1].float().mean() == pytest.approx(0.25, abs=0.035)
    assert first[:, 2].sum() == 1
    torch.testing.assert_close(first[-1], weak[-1])
    assert torch.equal(first[:, 0].bool(), ~first[:, 1:].bool().any(-1))


def test_logicst_rule_mining_is_document_local_and_support_aware():
    docs = [[(0, 1, 1), (1, 0, 2), (1, 2, 3), (2, 1, 3), (0, 2, 4)] for _ in range(3)]
    docs.append([(3, 4, 1)])
    rules = mine_logic_rules(docs, min_support=3, min_confidence=0.75)
    assert LogicRule("inverse", (1,), 2, 3, 0.75) in rules
    assert LogicRule("symmetric", (3,), 3, 6, 1.0) in rules
    assert LogicRule("composition", (1, 3), 4, 3, 1.0) in rules
    assert mine_logic_rules([[(0, 1, 1)], [(1, 0, 2)]], min_support=1) == ()


def test_logicst_gamma_anneals_flips_and_audited_labels_are_fixed():
    probs = torch.tensor([0.25, 0.8])
    assert logicst_diagnosis_score(probs, [True, False], gamma=4, epoch=1) == pytest.approx(0.1)
    pairs = [(0, 1), (1, 0)]
    rules = [LogicRule("symmetric", (1,), 1, 5, 1.0)]
    logits = torch.tensor([[0., 0.5], [0., -1.]])
    weak = torch.tensor([[1, 0], [1, 0]])
    early = logicst_diagnose(logits, pairs, weak, rules, gamma=2)
    late = logicst_diagnose(logits, pairs, weak, rules, gamma=2, epoch=10)
    assert early.flips == ((1, 1),) and late.flips == ((0, 1),)
    assert early.unresolved_conflicts == late.unresolved_conflicts == 0
    gold = torch.tensor([[0, 1], [1, 0]])
    locked = logicst_diagnose(logits, pairs, gold, rules, epoch=10)
    assert locked.flips == ((1, 1),)
    assert torch.equal(logicst_diagnose(logits, pairs, gold, rules, audited=True).labels, gold)
    bank = update_margin_bank(torch.zeros(1), logits, update_weight=0.5)
    torch.testing.assert_close(bank, torch.tensor([-0.125]))


def test_logicst_handles_new_conflicts_after_composition_flip():
    pairs = [(0, 1), (1, 2), (0, 2), (2, 0)]
    labels = torch.tensor([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0]])
    logits = torch.tensor([[0., 1., -4., -4.], [0., -4., 1., -4.],
                           [0., -4., -4., -1.], [0., -4., -4., -0.5]])
    rules = [LogicRule("composition", (1, 2), 3, 4, 1.0),
             LogicRule("symmetric", (3,), 3, 3, 1.0)]
    result = logicst_diagnose(logits, pairs, labels, rules)
    assert result.flips == ((2, 3), (3, 3))
    assert result.unresolved_conflicts == 0
    assert torch.equal(result.labels[2:, 3], torch.ones(2, dtype=labels.dtype))
    assert logicst_diagnose(logits, pairs, labels, rules, max_flips=1).unresolved_conflicts == 1


def test_audit_scores_formulas_top_ten_and_weak_only():
    probs = np.tile([0.9, 0.8], (2, 12, 1))
    probs[:, :10, 0] = np.array([0.8, 0.2])[:, None]
    logits = np.concatenate((np.zeros((2, 12, 1)), np.log(probs / (1 - probs))), axis=-1)
    weak = np.tile([0, 0, 1], (12, 1))
    pair_meta = {"min_sent_dist": np.ones(12)}
    scores = score_document(logits, pair_meta, weak, [0, 2, 8])
    assert scores["active_score"] == pytest.approx(4.0)
    assert scores["doremi_score"] == pytest.approx(math.log(0.68) + math.log(0.32))
    documents = [{"doc_id": 1, "fold": 0, "pair_meta": pair_meta, "orig_labels": weak,
                  "rev_labels": object()}]
    assert score_documents(documents, {1: logits}, [0, 2, 8]) == [
        {"doc_id": 1, "fold": 0, **scores}
    ]
    assert score_document(logits[:, :0], [], weak[:0], [2, 8])["active_score"] == 0
    assert score_document(np.concatenate([logits, logits[:1]]), pair_meta,
                          weak, [2, 8])["active_score"] > 0


def _scored_pool(n=300):
    return [{"doc_id": i, "fold": i % 3, "active_score": float(i), "doremi_score": float(i)}
            for i in range(n)]


def test_manifests_are_nested_balanced_and_use_exact_finite_population_weights():
    pool = _scored_pool()
    budgets = [30, 60, 120, 300]
    manifest = build_active_audit_manifests(pool, budgets, seeds=[7, 19])
    assert manifest == build_active_audit_manifests(reversed(pool), budgets, seeds=[7, 19])
    for entries in manifest["seeds"].values():
        previous = set()
        for budget in budgets:
            entry = entries[str(budget)]
            selected = set(entry["doc_ids"])
            assert len(selected) == budget and previous <= selected
            assert set(entry["pi_d"]) == set(range(300))
            assert sum(entry["pi_d"].values()) == pytest.approx(budget)
            assert sum(entry["w_d"][i] for i in selected) == pytest.approx(300)
            for fold in entry["folds"]:
                for cell in fold["strata"]:
                    assert cell["pi_d"] == cell["n_s"] / cell["N_s"] > 0
                    assert cell["w_d"] == 1 / cell["pi_d"]
                    assert set(cell["doc_ids"]) <= selected
            previous = selected
        assert [cell["n_s"] for cell in entries["30"]["folds"][0]["strata"]] == [2, 3, 5]
    assert manifest["seeds"]["7"]["30"]["doc_ids"] != manifest["seeds"]["19"]["30"]["doc_ids"]
    with pytest.raises(ValueError, match="nonempty"):
        build_active_audit_manifests(pool, [8], seeds=[7])


def test_paid_dev_recomputes_population_and_total_cost():
    manifest = build_active_audit_manifests(_scored_pool(), [0.01, 0.10],
                                            seeds=[2], paid_dev_ids=[1, 2, 3])
    entries = manifest["seeds"]["2"]
    assert not entries["0.01"]["available"]
    assert entries["0.01"]["doc_ids"] == []
    assert entries["0.10"]["n_train"] == 27
    assert len(entries["0.10"]["pi_d"]) == 297
    assert not ({1, 2, 3} & entries["0.10"]["pi_d"].keys())


def test_ht_selection_bias_1000_draws_and_doremi_zero_inclusion():
    pool = _scored_pool()
    truth = {i: 0.05 * i + (i % 7) * 0.2 for i in range(len(pool))}
    controls = {i: 0.05 * i + 0.6 for i in truth}
    result = verify_ht_selection_bias(pool, truth, controls, 60, seed=25)
    assert result["draws"] == 1000
    for name in ("active_ht", "dr_active_ht"):
        metrics = result[name]
        assert metrics["valid_draws"] == 1000
        assert abs(metrics["bias"]) < 4 * metrics["mc_se"]
        assert 0.85 < metrics["coverage_95"] < 0.995
    assert result["dr_active_ht"]["rmse"] < 0.5 * result["active_ht"]["rmse"]
    assert result["naive"]["bias"] > 1.0
    assert result["doremi_top_n"]["bias"] > result["naive"]["bias"]
    top = doremi_top_n(pool, 60)
    assert top["doc_ids"] == list(range(299, 239, -1))
    assert list(top["pi_d"].values()).count(0) == result["doremi_top_n"]["zero_inclusion_count"] == 240
    assert result["active_zero_inclusion_count"] == 0
    assert 0 < result["effective_sample_size"] < 60


def test_ht_total_and_ratio_at_census():
    pool = _scored_pool(12)
    truth = {i: float(i + 1) for i in range(12)}
    controls = {i: -5.0 for i in truth}
    total = verify_ht_selection_bias(pool, truth, controls, 12, target="total", draws=2)
    ratio = verify_ht_selection_bias(pool, truth, controls, 12, denominator_by_doc=truth,
                                     denominator_control_by_doc=controls, draws=2)
    assert total["truth"] == sum(truth.values())
    assert ratio["truth"] == 1.0
    for name in ("active_ht", "dr_active_ht", "naive", "doremi_top_n"):
        assert total[name]["bias"] == ratio[name]["bias"] == 0
