import hashlib
import itertools
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertModel, BertTokenizer, RobertaConfig, RobertaModel

from src import train as experiment
from src.imputer import ContextualOOFImputer, extract_pair_features
from src.losses import (
    at_loss,
    bounded_margin,
    decode_atlop,
    dr_step_loss,
    neg_downweight_at_loss,
    pa_fn_margin_loss,
    pair_components,
    paired_forward_bce_loss,
    soft_at_loss,
    ssr_pu_loss,
)
from src.model import ATLOPModel, process_long_input


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


def official_at_loss(logits, labels):
    threshold = torch.zeros_like(labels)
    threshold[:, 0] = 1
    labels = labels.clone()
    labels[:, 0] = 0
    positive = F.log_softmax(logits - (1 - labels - threshold) * 1e30, dim=-1)
    negative = F.log_softmax(logits - labels * 1e30, dim=-1)
    return -(positive * labels + negative * threshold).sum(-1)


@pytest.mark.parametrize("use_bounded", [True, False])
def test_hard_label_value_and_gradient_parity(use_bounded):
    generator = torch.Generator().manual_seed(51)
    delta = 12 * torch.rand((12, 96), generator=generator) - 6
    delta[2, :2] = torch.tensor([-6.0, 6.0])
    threshold = torch.randn((12, 1), generator=generator)
    threshold[2] = 0
    logits = torch.cat((threshold, threshold + delta), dim=1).requires_grad_()
    hard = (torch.rand(delta.shape, generator=generator) < 0.04).float()
    hard[0] = 0
    hard[1] = 1
    hard[2, :2] = 1
    labels = torch.cat(((hard.sum(-1, keepdim=True) == 0).float(), hard), -1)

    expected = at_loss(logits, labels, "none")
    actual = pair_components(logits, hard, use_bounded=use_bounded).sum(-1)
    assert (expected - actual).abs().max() < 1e-5
    official = official_at_loss(logits, labels)
    torch.testing.assert_close(expected, official, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(at_loss(logits, labels, "sum"), expected.sum())
    torch.testing.assert_close(at_loss(logits, labels), expected.mean())
    reference_gradient = torch.autograd.grad(official.sum(), logits)[0]
    actual_gradient = torch.autograd.grad(actual.sum(), logits)[0]
    torch.testing.assert_close(actual_gradient, reference_gradient, atol=1e-5, rtol=0)


def test_adversarial_signed_risk_stays_bounded():
    logits = torch.tensor([[0.0, -100.0], [0.0, -10000.0]], requires_grad=True)
    revised = torch.zeros_like(logits[:, 1:])
    imputed = torch.ones_like(revised)
    pi = torch.full((2,), 0.05)
    hard, control = (soft_at_loss(logits, m) for m in (revised, imputed))
    contribution = control + (hard - control) / pi
    bound = 2 * F.softplus(torch.tensor(8.0)) * (1 / pi - 1)
    assert torch.isfinite(contribution).all()
    assert (contribution >= -bound).all()
    torch.testing.assert_close(contribution[0], contribution[1])
    assert torch.isfinite(torch.autograd.grad(contribution.sum(), logits)[0]).all()
    unbounded = soft_at_loss(logits, imputed, use_bounded=False)
    torch.testing.assert_close(unbounded, -logits[:, 1])
    torch.testing.assert_close(torch.autograd.grad(unbounded.sum(), logits)[0],
                               torch.tensor([[1., -1.], [1., -1.]]))


def test_unbounded_hard_loss_gradient_with_large_opposing_margins():
    logits = torch.tensor([[0., -40., 40., -40.]], requires_grad=True)
    labels = torch.tensor([[0., 1., 1., 0.]])
    expected = official_at_loss(logits, labels).sum()
    actual = at_loss(logits, labels)
    torch.testing.assert_close(actual, expected)
    expected_grad = torch.autograd.grad(expected, logits)[0]
    actual_grad = torch.autograd.grad(actual, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


def test_bounded_margin_values_and_derivatives():
    delta = torch.tensor([-1e3, -8.0, -6.0, 0.0, 6.0, 8.0, 1e3], requires_grad=True)
    expected = 6 + 2 * torch.tensor(1.0).tanh()
    result = bounded_margin(delta)
    torch.testing.assert_close(result, torch.tensor([-8, -expected, -6, 0, 6, expected, 8]))
    grad = torch.autograd.grad(result.sum(), delta)[0]
    derivative = 1 - torch.tensor(1.0).tanh().square()
    torch.testing.assert_close(grad, torch.tensor([0, derivative, 1, 1, 1, derivative, 0]))


def test_fractional_gradient_and_components():
    logits = torch.tensor([[0.2, -7.1, 0.1, 2.0, 7.3], [-0.1, -1.2, 0.3, -0.8, 0.9]])
    logits.requires_grad_()
    m = torch.tensor([[0.3, 0.1, 0.6, 0.8], [0.75, 0.1, 0.9, 0.2]])

    def objective(scores):
        return soft_at_loss(scores, m).sum()

    z = bounded_margin(logits[:, 1:] - logits[:, :1])
    mass = z.exp()
    negative = (1 - m) * mass
    total = negative.sum(-1, keepdim=True)
    explicit_positive = torch.stack([
        m[:, i] * torch.log1p((1 + sum(m[:, j] * mass[:, j] for j in range(4) if j != i))
                              / mass[:, i])
        for i in range(4)
    ], dim=-1)
    expected = explicit_positive + negative * torch.log1p(total) / total
    torch.testing.assert_close(pair_components(logits, m), expected)

    analytic = torch.autograd.grad(objective(logits), logits)[0]
    perturbation = torch.zeros_like(logits)
    step = 0.005
    numerical = torch.zeros_like(logits)
    for idx in itertools.product(range(2), range(5)):
        perturbation[idx] = step
        numerical[idx] = (objective(logits.detach() + perturbation)
                          - objective(logits.detach() - perturbation)) / (2 * step)
        perturbation[idx] = 0
    torch.testing.assert_close(analytic, numerical, atol=2e-4, rtol=1e-3)


def test_soft_at_loss_penalizes_all_96_negative_relations():
    logits = torch.tensor([[0.0] + [8.0] * 3 + [-6.0] * 93], requires_grad=True)
    loss = 0.25 * soft_at_loss(logits, torch.zeros(1, 96)).sum()
    assert loss.item() > 2.0
    (gradient,) = torch.autograd.grad(loss, logits)
    assert (gradient[:, 1:] > 0).all()


@pytest.mark.parametrize("u_offset,lambda_g,full_audit,subtract_audit", [
    (4.0, 0.25, False, True),
    (0.0, 0.25, False, True),
    (4.0, 0.0, False, True),
    (0.0, 0.25, True, True),
    (0.0, 0.25, False, False),
])
def test_paired_step_gradient_matches_direct_autograd(u_offset, lambda_g, full_audit,
                                                      subtract_audit):
    shared = torch.tensor([[0.1, 0.2, -0.4]], requires_grad=True)
    only_u = torch.tensor([[0.0, -0.2, 0.1]], requires_grad=True)
    parameters = (shared, only_u)
    audited = [(2, 1.0), (3, 1.0)] if full_audit else [(2, 0.25), (3, 0.5)]
    unaudited = [] if full_audit else [0, 1]
    k_a = 1.0 if full_audit else 0.4
    beta = 0.05

    def doc_loss(index, stream):
        if stream == "full":
            logits = shared + (index + 1) * only_u
            return 0.1 * soft_at_loss(logits, [[0.1, 0.3]]).sum() + u_offset
        logits = shared * index
        hard = soft_at_loss(logits, [[0.0, 1.0]]).sum()
        control = soft_at_loss(logits, [[0.8, 0.4]]).sum()
        return hard, control

    audited_losses = [doc_loss(index, "audit") for index, _ in audited]
    hard = k_a * sum(loss / pi for (loss, _), (_, pi) in zip(audited_losses, audited)) / 2
    control_a = k_a * sum((1 / pi - 1) * control
                          for (_, control), (_, pi) in zip(audited_losses, audited)) / 2
    control_u = (1 - k_a) * sum(doc_loss(index, "full") for index in unaudited) / 2
    delta = control_u - control_a
    objective = hard + lambda_g * (delta.clamp_min(-beta) if subtract_audit else control_u)
    expected = torch.autograd.grad(objective, parameters, allow_unused=True)

    actual, diagnostics, clamped = experiment.paired_step(
        doc_loss, parameters, audited, unaudited, k_a, lambda_g=lambda_g, beta=beta,
        subtract_audit=subtract_audit, device=shared.device,
    )
    torch.testing.assert_close(actual, objective.detach())
    torch.testing.assert_close(diagnostics, torch.tensor([hard, control_u, control_a, delta]))
    assert clamped == (subtract_audit and not full_audit and u_offset == 0)
    if full_audit:
        assert diagnostics[-1].item() == 0
    if lambda_g == 0:
        torch.testing.assert_close(actual, hard.detach())
        (hard_grad,) = torch.autograd.grad(
            sum(doc_loss(index, "audit")[0] / pi for index, pi in audited) * k_a / 2, shared,
        )
        torch.testing.assert_close(shared.grad, hard_grad)
    for param, grad in zip(parameters, expected):
        if grad is None or (grad == 0).all():
            assert param.grad is None or (param.grad == 0).all()
        else:
            torch.testing.assert_close(param.grad, grad)


def test_unaudited_stream_covers_two_shuffled_passes_in_724_steps():
    pool = range(2632)
    stream = experiment.shuffled_passes(pool, random.Random(1337))
    draws = list(itertools.islice(stream, 724 * 8))
    assert len(draws) == 5_792
    for start in (0, len(pool)):
        assert sorted(draws[start:start + len(pool)]) == list(pool)
    assert len(set(draws[2 * len(pool):])) == 5_792 - 2 * len(pool)


def test_nndr_atgl_train_step(tmp_path, monkeypatch):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n*\na\nb\n", encoding="utf-8")
    tokenizer = BertTokenizer(str(vocab))
    BertModel(BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=16)).save_pretrained(tmp_path)
    rel2id = {"Na": 0, "P1": 1, "P2": 2}
    model = ATLOPModel(str(tmp_path), num_labels=len(rel2id), emb_size=8, block_size=4)
    monkeypatch.setattr(experiment, "new_model", lambda *_: model)
    weights_before = model.bilinear.weight.detach().clone()

    docs = [
        {"doc_id": i, "title": str(i), "sents": [["a", "b"]], "orig_labels": [],
         "vertexSet": [[{"sent_id": 0, "pos": [j, j + 1]}] for j in range(2)]}
        for i in range(2)
    ]
    docs[0]["rev_labels"] = [{"h": 0, "t": 1, "r": "P1"}]
    cache = tmp_path / "imputer"
    (cache / "docs").mkdir(parents=True)
    experiment.save_json(cache / "manifest.json", {})
    for i in range(2):
        np.savez(cache / "docs" / f"{i}.npz", m_d=np.full((2, 2), 0.2, dtype=np.float32))
    args = SimpleNamespace(
        seed=1337, variant="nndr_atgl", device="cpu", bf16=False, init_checkpoint=None,
        max_seq_length=32, margin_core=6.0, margin_tail=2.0, atgl_alpha=0.5,
        encoder_lr=5e-5, head_lr=1e-4, weight_decay=0.01, grad_accum=1,
        max_updates=1, warmup_ratio=0.06, save_update=None,
        grad_clip=1.0, lambda_g=0.25, ctrl_beta=0.05,
    )
    output = tmp_path / "output"
    experiment.fit_model(args, docs, {0: 0.5}, tokenizer, rel2id, output_dir=output,
                         imputer_dir=cache)
    record, = experiment.read_json(output / "history.json")
    assert record["updates"] == 1
    for key in ("mean_r_a", "mean_ctrl_u", "mean_ctrl_a", "mean_delta",
                "clamp_rate", "p95_grad_norm", "max_grad_norm"):
        assert np.isfinite(record[key])
    assert not torch.equal(model.bilinear.weight, weights_before)


@pytest.mark.parametrize("probabilities", [[1 / 6] * 6, [.05, .25, .1, .15, .3, .15]])
def test_finite_population_ht_unbiasedness(probabilities):
    samples = list(itertools.combinations(range(4), 2))
    probabilities = torch.tensor(probabilities, dtype=torch.float64)
    theta = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    hard = torch.tensor([1.1, -0.9, 0.8, 1.5], dtype=torch.float64) * theta + 3
    control = torch.tensor([0.15, -0.5, 2.8, 4.1], dtype=torch.float64) * theta.square() + 1
    pi = torch.zeros_like(hard)
    for probability, sample in zip(probabilities, samples):
        pi[list(sample)] += probability

    expectations = []
    for probability, sample in zip(probabilities, samples):
        # Enumerate independent size-one minibatches of both streams too.
        for full, audited in itertools.product(range(4), sample):
            step = dr_step_loss(control[[full]], hard[[audited]], control[[audited]],
                                pi[[audited]], len(sample) / len(hard))
            expectations.append(probability * step / 8)
    expected = torch.stack(expectations).sum()
    torch.testing.assert_close(expected, hard.mean(), atol=1e-12, rtol=0)
    gradient = torch.autograd.grad(expected, theta, retain_graph=True)[0]
    target_gradient = torch.autograd.grad(hard.mean(), theta)[0]
    torch.testing.assert_close(gradient, target_gradient, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "config_cls,model_cls,length,use_amp",
    [(BertConfig, BertModel, 1024, True), (RobertaConfig, RobertaModel, 640, False)],
)
def test_atlop_long_encoder_forward_backward(tmp_path, config_cls, model_cls, length, use_amp):
    config = config_cls(vocab_size=32, hidden_size=16, num_attention_heads=2,
                        num_hidden_layers=1, intermediate_size=32,
                        hidden_dropout_prob=0, attention_probs_dropout_prob=0,
                        max_position_embeddings=514)
    model_cls(config).save_pretrained(tmp_path)
    model = ATLOPModel(str(tmp_path), emb_size=16, block_size=4, grad_checkpointing=True)
    assert model.encoder.config._attn_implementation == "eager"
    assert model.encoder.is_gradient_checkpointing
    assert model.encoder.encoder.layer[0]._gradient_checkpointing_func.keywords["use_reentrant"] is False

    ids = torch.randint(4, 32, (2, length), generator=torch.Generator().manual_seed(14))
    ids[:, 0] = 0 if config.model_type == "roberta" else 2
    ids[0, -1] = ids[1, 20] = 2 if config.model_type == "roberta" else 3
    ids[1, 21:] = config.pad_token_id
    mask = ids.ne(config.pad_token_id) if config.model_type == "roberta" else torch.ones_like(ids)
    mask[1, 21:] = 0
    positions = [[[(8, 10), (510, 512)], [(length - 4, length - 2)], [(length, length + 1)]],
                 [[(1, 4)], [(7, 9)]]]
    pairs = [[(0, 1), (1, 0), (0, 2)], [(0, 1), (1, 0)]]

    seen = []

    def record(_model, _args, kwargs, output):
        attn = output.attentions[-1]
        attn.retain_grad()
        seen.append((kwargs["input_ids"].shape, attn))

    hook = model.encoder.register_forward_hook(record, with_kwargs=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_amp):
        result = model(ids, mask, positions, pairs, return_pair_emb=True)
        loss = soft_at_loss(result["logits"], torch.zeros(5, 96)).mean()
    hook.remove()
    assert seen[0][0] == (4 if length == 1024 else 3, 512)
    assert result["pair_counts"] == [3, 2]
    assert result["logits"].shape == (5, 97)
    assert result["pair_emb"].shape == (5, 16)
    assert not result["pair_emb"].requires_grad
    assert result["pair_emb"].dtype == torch.float32
    loss.backward()
    assert seen[0][1].grad.abs().sum() > 0
    assert model.encoder.embeddings.word_embeddings.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.bilinear.weight.grad).all()

    with torch.no_grad():
        _, attention = process_long_input(model.encoder, ids, mask, 512, model.end_tokens)
        torch.testing.assert_close(attention[0].sum(-1), torch.ones((2, length)))
        assert (attention[0, :, 0, -1] == 0).all()
        assert (attention[1, :, :, 512:] == 0).all()


def make_imputer_data():
    rng = np.random.default_rng(18)
    documents, audits = [], {}
    for fold, index in itertools.product(range(3), range(4)):
        doc_id = 10 * fold + index
        n = 6
        original = rng.random((n, 96)) < .08
        revised = np.where(original, rng.random((n, 96)) > .35,
                           rng.random((n, 96)) < .12)
        documents.append({
            "doc_id": doc_id,
            "fold": fold,
            "pair_meta": {"min_sent_dist": np.arange(n), "cooccur": np.arange(n) == 0,
                          "h_mentions": 3, "t_mentions": 2, "doc_sents": 10},
            "orig_labels": original,
            "rev_labels": revised,
            "teacher_logits": rng.normal(size=(n, 97)).astype(np.float32),
            "pair_emb": rng.normal(size=(n, 16)).astype(np.float32),
        })
        audits[doc_id] = .25 + fold * .1
    return documents, audits


@pytest.mark.parametrize("variance_mode", ["loss", "gradient"])
def test_imputer_strict_fold_isolation(variance_mode):
    documents, audit_probabilities = make_imputer_data()
    frequencies = np.arange(96)
    views = {}
    for source in (1, 2):
        views[frozenset((0, source))] = {
            doc["doc_id"]: {
                "teacher_logits": doc["teacher_logits"] * (1 + source / 10),
                "pair_emb": doc["pair_emb"],
            }
            for doc in documents if doc["fold"] in (0, source)
        }

    def fit(docs):
        imputer = ContextualOOFImputer(negative_keep_rate=.35, variance_mode=variance_mode)
        return imputer.fit_fold(docs, 0, frequencies, audit_probabilities, views)

    def digest(result):
        imputed, shrinkage = result
        arrays = [imputed[doc_id] for doc_id in sorted(imputed)] + [shrinkage]
        return hashlib.sha256(b"".join(x.tobytes() for x in arrays)).hexdigest()

    expected = fit(documents)
    changed = [dict(doc, rev_labels=~doc["rev_labels"]) if doc["fold"] == 0 else doc
               for doc in documents]
    assert digest(fit(changed)) == digest(expected)
    withheld = [{k: v for k, v in doc.items() if k != "rev_labels"} if doc["fold"] == 0
                else doc for doc in documents]
    assert digest(fit(withheld)) == digest(expected)
    source_changed = [dict(doc, rev_labels=~doc["rev_labels"]) if doc["fold"] == 1 else doc
                      for doc in documents]
    assert digest(fit(source_changed)) != digest(expected)

    imputed, shrinkage = expected
    assert list(imputed) == [0, 1, 2, 3]
    assert shrinkage.shape == (96,)
    assert shrinkage.dtype == np.float32
    assert np.any(shrinkage > 0)
    assert np.all((0 <= shrinkage) & (shrinkage <= 1))
    for m in imputed.values():
        assert m.shape == (6, 96) and m.dtype == np.float32
        assert np.all((0 < m) & (m < 1))


def test_subsampling_log_odds_offsets_on_both_branches():
    observed = np.repeat([0, 1], 40)
    # After keeping all positives and a quarter of negatives, this fixture
    # has equal sampled class counts and population P(Y=1)=.20 per branch.
    sampled_y = np.tile(np.repeat([True, False], 20), 2)
    features = np.zeros((80, 4), dtype=np.float32)
    features[:, 3] = observed
    sample = [(features, np.zeros(80, dtype=np.int64), sampled_y, 4.0)]
    query = np.zeros((2, 1, 4), dtype=np.float32)
    query[1, 0, 3] = 1
    for method in ("offset", "ipw"):
        imputer = ContextualOOFImputer(negative_keep_rate=.25, sampling_correction=method)
        branches = imputer._fit_branches(sample, 1)
        np.testing.assert_allclose(imputer._predict(branches, query), .2, atol=1e-6)


def test_feature_candidate_order_and_shape():
    doc = make_imputer_data()[0][0]
    logits = doc["teacher_logits"]
    features = extract_pair_features(doc["pair_meta"], logits, doc["orig_labels"],
                                     np.arange(96), doc["pair_emb"])
    assert features.shape == (6, 96, 27)
    assert features.dtype == np.float32
    np.testing.assert_array_equal(features[..., 0], logits[:, 1:] - logits[:, :1])
    np.testing.assert_array_equal(features[..., 3], doc["orig_labels"])
    np.testing.assert_array_equal(features[:, 87, -16:], doc["pair_emb"])


def test_baseline_losses_and_threshold_decoder():
    logits = torch.tensor([[0., 2., 1., 1.], [2., 2., 0., -1.]], requires_grad=True)
    orig = torch.tensor([[0., 1., 0., 0.], [1., 0., 0., 0.]])
    rev = torch.tensor([[0., 1., 1., 0.], [0., 1., 0., 0.]])
    torch.testing.assert_close(neg_downweight_at_loss(logits, orig, 1), at_loss(logits, orig))
    torch.testing.assert_close(pa_fn_margin_loss(logits, orig, rev, alpha=.5),
                               at_loss(logits, rev) + .25)
    delta = logits[:, 1:] - logits[:, :1]
    corrected = paired_forward_bce_loss(logits, orig, torch.ones(3), torch.zeros(3))
    torch.testing.assert_close(corrected, F.binary_cross_entropy_with_logits(delta, orig[:, 1:]))
    prior = torch.tensor([.5, 0., 0.])
    expected_pu = ((delta[:, 0] * torch.tensor([1., -1.]) - .25).square() / 4).mean()
    expected_pu = expected_pu + ((delta[:, 1:] + .25).square() / 4).mean(0).sum()
    torch.testing.assert_close(ssr_pu_loss(logits, orig, prior), expected_pu)
    decoded = decode_atlop(logits, num_labels=4, max_pred_per_pair=2)
    assert torch.equal(decoded.sum(-1), torch.tensor([2., 1.]))
    assert decoded[0, 1] == decoded[1, 0] == 1
    assert decoded[1, 1] == 0
