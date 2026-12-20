import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score
from transformers import BertConfig, BertModel, BertTokenizer

from scripts import run
from src import train as experiment
from src.data import DocREDataset
from src.model import ATLOPModel


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", *map(str, args)])
    run.main()


@pytest.fixture(scope="module")
def audit_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit_teachers")
    backbone = root / "bert"
    backbone.mkdir()
    vocab = backbone / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n*\na\nb\n", encoding="utf-8")
    BertTokenizer(str(vocab)).save_pretrained(backbone)
    BertModel(BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=16)).save_pretrained(backbone)
    rel2id = {"Na": 0, **{f"P{i}": i for i in range(1, 97)}}
    seen = {"h": 0, "t": 1, "r": "P1"}
    docs = [
        {
            "doc_id": i, "fold": i % 5, "title": str(i), "sents": [["a", "b"]],
            "vertexSet": [[{"sent_id": 0, "pos": [j, j + 1]}] for j in range(2)],
            "orig_labels": [seen],
            "rev_labels": [seen] * (i % 2) + [{"h": 1, "t": 0, "r": f"P{i % 5 + 2}"}],
        }
        for i in range(11)
    ]
    data = root / "data"
    experiment.save_json(data / "rel2id.json", rel2id)
    experiment.save_json(data / "paired_train.json", docs)
    experiment.save_json(data / "audit_manifests.json", {
        "audit_split_dev": {
            "paid_dev_ids": [10],
            "seeds": {"1337": {"0.1": {
                "available": True, "doc_ids": list(range(5)),
                "folds": [{"doc_ids": [i], "pi_d": 0.5} for i in range(5)],
            }}},
        },
    })

    def model_factory(args, relations):
        return ATLOPModel(args.model_name_or_path, num_labels=len(relations),
                          emb_size=8, block_size=4, grad_checkpointing=args.grad_checkpointing)

    common = [
        "--data-dir", data, "--runs-dir", root, "--model-name-or-path", backbone,
        "--dev-track", "audit_split_dev", "--device", "cpu", "--no-bf16",
        "--no-grad-checkpointing", "--max-seq-length", 32, "--max-updates", 2, "--grad-accum", 1,
    ]
    warm_start = root / "atlop_orig" / "warm_start.pt"
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(experiment, "new_model", model_factory)
            run_cli(patch, "train", *common, "--variant", "atlop_orig", "--defer-eval",
                    "--output-dir", warm_start.parent, "--save-update", 1)
            teacher_args = [*common, "--init-checkpoint", warm_start, "--temperature", 2.0]
            run_cli(patch, "train-audit-teachers", *teacher_args)
            yield SimpleNamespace(root=root, data=data, docs=docs, rel2id=rel2id,
                                  backbone=backbone, warm_start=warm_start, common=common,
                                  teacher_args=teacher_args, model_factory=model_factory,
                                  cache=root / "audit_imputer/bert-base-cased_s1337/audit_split_dev_b0.1_a1337")
    finally:
        torch.set_num_threads(threads)


def test_audit_teacher_fold_isolation(audit_run, monkeypatch, tmp_path):
    run_data = audit_run
    changed = [dict(doc, rev_labels=doc["orig_labels"]) if doc["fold"] == 0 else doc
               for doc in run_data.docs]
    experiment.save_json(run_data.data / "paired_train.json", changed)
    try:
        run_cli(monkeypatch, "train-audit-teachers", *run_data.teacher_args, "--output-dir", tmp_path)
    finally:
        experiment.save_json(run_data.data / "paired_train.json", run_data.docs)

    for doc_id in (0, 5):
        path = Path("docs") / f"{doc_id}.npz"
        assert (tmp_path / path).read_bytes() == (run_data.cache / path).read_bytes()
    path = Path("docs/1.npz")
    assert (tmp_path / path).read_bytes() != (run_data.cache / path).read_bytes()


def test_audit_teacher_calibration_and_diagnostics(audit_run):
    run_data = audit_run
    args = SimpleNamespace(model_name_or_path=run_data.backbone, grad_checkpointing=False)
    tokenizer = BertTokenizer.from_pretrained(run_data.backbone)
    data = DocREDataset(run_data.docs, tokenizer, run_data.rel2id, max_seq_length=32)
    audited_scores, audited_s, audited_y = [], [], []
    for fold in range(5):
        checkpoint = torch.load(run_data.cache / "folds" / f"fold_{fold}" / "best.pt",
                                weights_only=True)
        source = [i for i in range(5) if i != fold]
        assert checkpoint["config"]["audited_ids"] == source
        assert checkpoint["update"] == 2
        model = run_data.model_factory(args, run_data.rel2id).eval()
        model.load_state_dict(checkpoint["model"])
        deleted_s1 = sum(run_data.docs[i]["orig_labels"][0] not in run_data.docs[i]["rev_labels"]
                         for i in source)
        keep = 1 - (deleted_s1 + 0.5) / (len(source) + 1)
        for doc_id in (fold, fold + 5):
            sample = data[doc_id]
            observed = sample["orig_labels"][:, 1:].numpy().astype(bool)
            ids = torch.tensor([sample["input_ids"]])
            with torch.inference_mode():
                logits = model(ids, torch.ones_like(ids), [sample["entity_pos"]],
                               [sample["hts"]])["logits"].numpy()
            with np.load(run_data.cache / "docs" / f"{doc_id}.npz") as archive:
                m_d = archive["m_d"]
            assert m_d.dtype == np.float32 and m_d.shape == (2, 96)
            margin = (logits[:, 1:] - logits[:, :1]) / 2.0
            np.testing.assert_allclose(m_d[~observed], 1 / (1 + np.exp(-margin[~observed])),
                                       rtol=1e-6)
            np.testing.assert_allclose(m_d[observed], keep)
            if doc_id == fold:
                audited_scores.append(m_d.ravel())
                audited_s.append(observed.ravel())
                audited_y.append(sample["rev_labels"][:, 1:].numpy().ravel())
    assert not (run_data.cache / "docs/10.npz").exists()
    p, s, y = map(np.concatenate, (audited_scores, audited_s, audited_y))
    p0, y0 = p[~s], y[~s].astype(bool)
    diagnostics = experiment.read_json(run_data.cache / "diagnostics.json")
    assert diagnostics["s0_auprc"] == pytest.approx(average_precision_score(y0, p0))
    assert diagnostics["s0_ratio"] == pytest.approx(p0.sum(dtype=np.float64) / y0.sum())
    assert diagnostics["s0_brier"] == pytest.approx(np.mean((p0 - y0) ** 2))
    assert diagnostics["s0_mean_pos"] == pytest.approx(p0[y0].mean())
    assert diagnostics["s0_mean_neg"] == pytest.approx(p0[~y0].mean())
    assert diagnostics["s0_frac_pos_gt_05"] == pytest.approx((p0[y0] > 0.5).mean())
    assert diagnostics["oof_auprc"] == pytest.approx(average_precision_score(y, p))
    assert diagnostics["oof_brier"] == pytest.approx(np.mean((p - y) ** 2))


def test_audit_teacher_cache_resume_and_nndr_cli(audit_run, monkeypatch, tmp_path):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("A completed fold was retrained")

    with monkeypatch.context() as patch:
        patch.setattr(experiment, "fit_model", unexpected_fit)
        run_cli(patch, "train-audit-teachers", *audit_run.teacher_args)

    output = tmp_path / "student"
    args = [
        "train", *audit_run.common, "--variant", "nndr_atloss", "--no-bounded-margin",
        "--imputer-dir", audit_run.cache, "--output-dir", output, "--defer-eval",
        "--init-checkpoint", audit_run.warm_start, "--lambda-g", 0.5,
    ]
    run_cli(monkeypatch, *args)
    config = experiment.read_json(output / "config.json")
    assert config["bounded_margin"] is False
    assert config["imputer_manifest_sha256"] == experiment.file_digest(
        audit_run.cache / "manifest.json",
    )
    assert experiment.read_json(output / "metrics.json")["updates"] == 2
    assert (output / "best.pt").is_file()
    manifest_path = audit_run.cache / "manifest.json"
    manifest = experiment.read_json(manifest_path)
    try:
        for key in ("dev_track", "budget", "audit_seed", "rel2id", "pi_audit",
                    "visible_data_sha256"):
            experiment.save_json(manifest_path, dict(manifest, **{key: None}))
            with pytest.raises(ValueError, match="Imputer cache does not match"):
                run_cli(monkeypatch, *args)
    finally:
        experiment.save_json(manifest_path, manifest)


def test_audit_teacher_rejects_checkpoint_with_wrong_pool_or_revisions(
    audit_run, monkeypatch, tmp_path,
):
    checkpoint = torch.load(audit_run.warm_start, weights_only=True)
    path = tmp_path / "invalid.pt"
    for key, value, reason in (
        ("original_pool_sha256", "different", "different original-label pool"),
        ("revised_train_docs", 1, "zero revised training docs"),
    ):
        invalid = dict(checkpoint, config=dict(checkpoint["config"], **{key: value}))
        torch.save(invalid, path)
        with pytest.raises(ValueError, match=reason):
            run_cli(monkeypatch, "train-audit-teachers", *audit_run.teacher_args,
                    "--init-checkpoint", path, "--output-dir", tmp_path)


def test_atgl_control_and_soft_paired_variants(audit_run, monkeypatch, tmp_path):
    for variant, extra in (
        ("finetune_atgl", ["--init-checkpoint", audit_run.warm_start, "--atgl-alpha", 8.0]),
        ("soft_atgl_paired", [
            "--init-checkpoint", audit_run.warm_start, "--imputer-dir", audit_run.cache,
            "--no-bounded-margin", "--atgl-alpha", 8.0, "--lambda-g", 1.0,
        ]),
        ("atlop_oracle_atgl", ["--atgl-alpha", 8.0]),
    ):
        out = tmp_path / variant
        run_cli(monkeypatch, "train", *audit_run.common, "--variant", variant,
                "--output-dir", out, "--defer-eval", *extra)
        assert (out / "best.pt").is_file()
        metrics = experiment.read_json(out / "metrics.json")
        assert metrics["updates"] == 2
        if variant == "soft_atgl_paired":
            hist = experiment.read_json(out / "history.json")
            assert hist[-1]["clamp_rate"] == 0.0


@pytest.mark.parametrize("coefficient", [0., 1.])
def test_matched_pair_recovery(audit_run, monkeypatch, tmp_path, coefficient):
    """A mid-epoch stop preserves the stream, dropout, optimizer and epoch statistics."""
    from functools import partial
    from scripts.run_kbs_ablation import Recovery

    def train_to(out):
        run_cli(monkeypatch, "train", *audit_run.common, "--variant", "soft_atgl_paired",
                "--init-checkpoint", audit_run.warm_start, "--imputer-dir", audit_run.cache,
                "--no-bounded-margin", "--atgl-alpha", 8., "--lambda-g", coefficient,
                "--output-dir", out, "--defer-eval", "--select-last", "--max-updates", 13)

    class Interrupted(Recovery):
        def save(self, update, *args):
            super().save(update, *args)
            if update == 11:
                raise InterruptedError

    target = tmp_path/"target"
    reference = tmp_path/"uninterrupted"
    train_to(reference)
    baseline = experiment.fit_model
    monkeypatch.setattr(experiment, "fit_model", partial(baseline, paired_recovery=Interrupted(target, 11)))
    with pytest.raises(InterruptedError):
        train_to(target)
    recovery = Recovery(target, 11)
    monkeypatch.setattr(experiment, "fit_model", partial(baseline, paired_recovery=recovery))
    train_to(target)
    assert recovery.update == 11
    assert experiment.read_json(target/"history.json") == experiment.read_json(reference/"history.json")
    expected, actual = [torch.load(folder/"best.pt", weights_only=True)["model"]
                        for folder in (reference, target)]
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


def test_paired_step_direct_backward_matches_exact_gradient():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(4, 3))
    x = torch.randn(6, 4)

    def doc_loss(index, stream):
        val = (x[index] @ w).pow(2).mean()
        if stream == "audit":
            return val, (x[index] @ w.detach()).sin().mean()
        return val

    w.grad = None
    experiment.paired_step(
        doc_loss, (w,), [(0, 0.2), (1, 0.2)], [2, 3, 4], 0.2,
        lambda_g=1.0, beta=0.05, subtract_audit=False, device=torch.device("cpu"),
    )
    got = w.grad.clone()

    # Closed-form reference: (0.2 / 2 / 0.2) * (L0 + L1) + 1.0 * ((1 - 0.2) / 3) * (L2 + L3 + L4)
    w.grad = None
    ref = 0.5 * ((x[0] @ w).pow(2).mean() + (x[1] @ w).pow(2).mean()) + (0.8 / 3.0) * (
        (x[2] @ w).pow(2).mean() + (x[3] @ w).pow(2).mean() + (x[4] @ w).pow(2).mean()
    )
    ref.backward()
    torch.testing.assert_close(got, w.grad, rtol=1e-6, atol=1e-6)
