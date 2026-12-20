"""Fast CPU smoke and audit-isolation tests for scripts/run_external.py."""

import hashlib
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from scripts import run_external
from src import train as experiment
from src.model import ATLOPModel


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run_external.py", *map(str, args)])
    run_external.main()


def _text_sha256(sents):
    text = " ".join(" ".join(sent) for sent in sents)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_doc(doc_id, fold, prefix, rels, *, include_source_id=False):
    sents = [
        ["a", "b", "c"],
        ["d", "a", "b"],
    ]
    vertex_set = [
        [{"name": "a", "sent_id": 0, "pos": [0, 1], "type": "entity"}],
        [{"name": "b", "sent_id": 0, "pos": [1, 2], "type": "entity"}],
        [{"name": "d", "sent_id": 1, "pos": [0, 1], "type": "entity"}],
    ]
    base = {
        "doc_id": doc_id,
        "title": f"{prefix}_{doc_id}",
        "text_sha256": _text_sha256(sents),
        "fold": fold,
        "sents": sents,
        "vertexSet": vertex_set,
    }
    if include_source_id:
        base["source_id"] = 1000 + doc_id
    return base, list(rels)


def _write_synthetic_corpus(
    data_root,
    corpus,
    *,
    num_docs=15,
    include_dev=False,
    mechanism="structured",
    rho=0.5,
    mask_seed=1337,
    audit_seed=1337,
    budget="0.20",
):
    cdir = data_root / corpus
    rel2id = {"Na": 0, "rel_a": 1, "rel_b": 2, "rel_c": 3, "rel_d": 4}
    experiment.save_json(cdir / "rel2id.json", rel2id)

    weak_docs, clean_docs = [], []
    for doc_id in range(num_docs):
        fold = doc_id % 5
        weak_rels = [{"h": 0, "t": 1, "r": "rel_a"}]
        clean_rels = [
            {"h": 0, "t": 1, "r": "rel_a"},
            {"h": 0, "t": 2, "r": f"rel_{'bcd'[doc_id % 3]}"},
        ]
        if doc_id % 2 == 1:
            clean_rels.append({"h": 2, "t": 1, "r": "rel_d"})
        base_w, _ = _make_doc(doc_id, fold, corpus, weak_rels, include_source_id=False)
        base_c, _ = _make_doc(doc_id, fold, corpus, clean_rels, include_source_id=include_dev)
        weak_docs.append({**base_w, "orig_labels": weak_rels})
        clean_docs.append({**base_c, "labels": clean_rels})

    vis_dir = cdir / "visible" / f"{mechanism}_rho{rho:g}_seed{mask_seed}"
    experiment.save_json(vis_dir / "train_weak.json", weak_docs)
    experiment.save_json(
        vis_dir / "visible_meta.json",
        {
            "num_docs": len(weak_docs),
            "zero_positive_docs": 0,
            "visible_positive_triples": sum(len(d["orig_labels"]) for d in weak_docs),
            "visible_rel_freqs": {"rel_a": len(weak_docs)},
        },
    )
    experiment.save_json(cdir / "sealed" / "clean_train.json", clean_docs)

    # Audit 1 doc per fold (doc_ids 0, 1, 2, 3, 4) so 5-fold and 4-fold (val_fold=0) both work.
    audited_ids = list(range(5))
    folds_manifest = [
        {
            "fold": k,
            "N_k": sum(1 for d in weak_docs if d["fold"] == k),
            "n_k": 1,
            "pi_d": 1.0 / sum(1 for d in weak_docs if d["fold"] == k),
            "doc_ids": [k],
        }
        for k in range(5)
    ]
    experiment.save_json(
        cdir / "audit_manifests.json",
        {
            "num_docs": num_docs,
            "num_folds": 5,
            "seeds": {
                str(audit_seed): {
                    budget: {
                        "n_total": len(audited_ids),
                        "doc_ids": audited_ids,
                        "folds": folds_manifest,
                    }
                }
            },
        },
    )

    if include_dev:
        dev_docs = []
        for idx in range(4):
            base_d, labels_d = _make_doc(
                idx,
                0,
                f"{corpus}_dev",
                [
                    {"h": 0, "t": 1, "r": "rel_a"},
                    {"h": 0, "t": 2, "r": "rel_b"},
                ],
                include_source_id=True,
            )
            del base_d["fold"]
            dev_docs.append({**base_d, "labels": labels_d})
        experiment.save_json(cdir / "dev.json", dev_docs)

    return SimpleNamespace(
        corpus_dir=cdir,
        rel2id=rel2id,
        weak_docs=weak_docs,
        clean_docs=clean_docs,
        audited_ids=set(audited_ids),
    )


@pytest.fixture(scope="module")
def ext_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("external_runner")
    backbone = root / "tiny_bert"
    backbone.mkdir()
    vocab = backbone / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n*\na\nb\nc\nd\n", encoding="utf-8")
    BertTokenizer(str(vocab)).save_pretrained(backbone)
    BertModel(
        BertConfig(
            vocab_size=10,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
        )
    ).save_pretrained(backbone)

    data_root = root / "external_data"
    hacred = _write_synthetic_corpus(data_root, "hacred", num_docs=15, include_dev=True)
    dwie = _write_synthetic_corpus(data_root, "dwie", num_docs=15, include_dev=False)

    def model_factory(args, relations):
        return ATLOPModel(
            args.model_name_or_path,
            num_labels=len(relations),
            emb_size=8,
            block_size=4,
            grad_checkpointing=args.grad_checkpointing,
        )

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(experiment, "new_model", model_factory)
            yield SimpleNamespace(
                root=root,
                backbone=backbone,
                data_root=data_root,
                hacred=hacred,
                dwie=dwie,
                model_factory=model_factory,
            )
    finally:
        torch.set_num_threads(threads)


def _common_args(env, corpus, *, runs_dir, val_fold=None):
    args = [
        "--corpus", corpus,
        "--mechanism", "structured",
        "--rho", "0.5",
        "--mask-seed", "1337",
        "--audit-seed", "1337",
        "--budget", "0.20",
        "--data-root", env.data_root,
        "--runs-dir", runs_dir,
        "--model-name-or-path", env.backbone,
        "--device", "cpu",
        "--no-bf16",
        "--no-grad-checkpointing",
        "--max-seq-length", "32",
        "--max-updates", "2",
        "--grad-accum", "1",
    ]
    if val_fold is not None:
        args.extend(["--val-fold", str(val_fold)])
    return args


def _snapshot_tree_bytes(directory, *, exclude_names=()):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in exclude_names
    }


def _strip_timing(metrics):
    return {k: v for k, v in metrics.items() if k != "elapsed_seconds"}


def test_hacred_end_to_end_and_strict_audit_isolation(ext_env, monkeypatch, tmp_path):
    """Verify atlop_orig -> train-audit-teachers -> finetune_atgl & soft_atgl_paired,
    and prove mutating rev_labels on unaudited docs produces byte-identical artifacts."""
    runs_dir = tmp_path / "runs"
    common = _common_args(ext_env, "hacred", runs_dir=runs_dir)

    # 1. Pretrain atlop_orig (supports direct flag invocation without explicit "train" subcommand)
    orig_dir = tmp_path / "atlop_orig"
    run_cli(
        monkeypatch,
        *common,
        "--variant", "atlop_orig",
        "--output-dir", orig_dir,
        "--save-update", "1",
    )
    warm_start = orig_dir / "warm_start.pt"
    assert warm_start.is_file()
    for fname in ("config.json", "history.json", "best.pt", "metrics.json", "dev_predictions.json"):
        assert (orig_dir / fname).is_file()
    orig_metrics = experiment.read_json(orig_dir / "metrics.json")
    assert orig_metrics["eval_split"] == "hacred_dev"
    assert "f1" in orig_metrics and "precision" in orig_metrics and "recall" in orig_metrics
    assert "intra_f1" in orig_metrics and "inter_f1" in orig_metrics
    assert "long_tail_bottom50_f1" in orig_metrics
    assert orig_metrics["revised_only_recall"] is None

    # 2. Run train-audit-teachers, finetune_atgl, and soft_atgl_paired on original clean_train
    imputer_dir = tmp_path / "audit_teachers"
    ft_dir = tmp_path / "finetune_atgl"
    soft_dir = tmp_path / "soft_atgl_paired"

    def run_pipeline():
        for d in (imputer_dir, ft_dir, soft_dir):
            if d.exists():
                shutil.rmtree(d)
        run_cli(
            monkeypatch,
            "train-audit-teachers",
            *common,
            "--init-checkpoint", warm_start,
            "--temperature", "2.0",
            "--output-dir", imputer_dir,
        )
        run_cli(
            monkeypatch,
            "train",
            *common,
            "--variant", "finetune_atgl",
            "--init-checkpoint", warm_start,
            "--atgl-alpha", "8.0",
            "--output-dir", ft_dir,
        )
        run_cli(
            monkeypatch,
            "train",
            *common,
            "--variant", "soft_atgl_paired",
            "--init-checkpoint", warm_start,
            "--imputer-dir", imputer_dir,
            "--no-bounded-margin",
            "--atgl-alpha", "8.0",
            "--lambda-g", "1.0",
            "--output-dir", soft_dir,
        )
        return (
            _snapshot_tree_bytes(imputer_dir, exclude_names=("metrics.json",)),
            _snapshot_tree_bytes(ft_dir, exclude_names=("metrics.json",)),
            _snapshot_tree_bytes(soft_dir, exclude_names=("metrics.json",)),
            _strip_timing(experiment.read_json(ft_dir / "metrics.json")),
            _strip_timing(experiment.read_json(soft_dir / "metrics.json")),
        )

    base_imp, base_ft, base_soft, base_ft_m, base_soft_m = run_pipeline()
    assert len([k for k in base_imp if k.startswith("docs/") and k.endswith(".npz")]) == 15
    assert (soft_dir / "best.pt").is_file()
    assert experiment.read_json(soft_dir / "history.json")[-1]["clamp_rate"] == 0.0
    assert base_soft_m["eval_split"] == "hacred_dev"

    # 3. Mutate clean_train.json labels on ALL unaudited docs -> must remain byte-identical!
    clean_path = ext_env.hacred.corpus_dir / "sealed" / "clean_train.json"
    original_clean = experiment.read_json(clean_path)
    mutated_unaudited = [
        dict(doc, labels=[{"h": 1, "t": 0, "r": "rel_d"}, {"h": 2, "t": 0, "r": "rel_c"}])
        if doc["doc_id"] not in ext_env.hacred.audited_ids
        else doc
        for doc in original_clean
    ]
    try:
        experiment.save_json(clean_path, mutated_unaudited)
        mut_imp, mut_ft, mut_soft, mut_ft_m, mut_soft_m = run_pipeline()
    finally:
        experiment.save_json(clean_path, original_clean)

    assert mut_imp == base_imp, "train-audit-teachers leaked unaudited rev_labels!"
    assert mut_ft == base_ft, "finetune_atgl leaked unaudited rev_labels!"
    assert mut_soft == base_soft, "soft_atgl_paired leaked unaudited rev_labels!"
    assert mut_ft_m == base_ft_m
    assert mut_soft_m == base_soft_m

    # 4a. Fold-isolation positive control: mutating audited doc 0 (fold 0) leaves
    # fold-0 teacher predictions unchanged, while changing fold-1 teacher predictions.
    mutated_fold0 = [
        dict(doc, labels=[{"h": 1, "t": 0, "r": "rel_d"}])
        if doc["doc_id"] == 0
        else doc
        for doc in original_clean
    ]
    try:
        experiment.save_json(clean_path, mutated_fold0)
        shutil.rmtree(imputer_dir)
        run_cli(
            monkeypatch,
            "train-audit-teachers",
            *common,
            "--init-checkpoint", warm_start,
            "--temperature", "2.0",
            "--output-dir", imputer_dir,
        )
        fold0_imp = _snapshot_tree_bytes(imputer_dir, exclude_names=("metrics.json",))
    finally:
        experiment.save_json(clean_path, original_clean)

    assert fold0_imp["docs/0.npz"] == base_imp["docs/0.npz"]
    assert fold0_imp["docs/1.npz"] != base_imp["docs/1.npz"]

    # 4b. Student sensitivity positive control: mutating audited docs MUST change outputs.
    mutated_audited = [
        dict(doc, labels=[{"h": 1, "t": 0, "r": "rel_d"}])
        if doc["doc_id"] in ext_env.hacred.audited_ids
        else doc
        for doc in original_clean
    ]
    try:
        experiment.save_json(clean_path, mutated_audited)
        pos_imp, pos_ft, pos_soft, _, _ = run_pipeline()
    finally:
        experiment.save_json(clean_path, original_clean)

    assert pos_imp["docs/0.npz"] != base_imp["docs/0.npz"]
    assert pos_ft["best.pt"] != base_ft["best.pt"]
    assert pos_soft["best.pt"] != base_soft["best.pt"]


def test_dwie_val_fold_and_all_variants(ext_env, monkeypatch, tmp_path):
    """Verify DWIE held-out fold validation (including revised_only_recall),
    --defer-eval full 5-fold mode, eval-dev, and remaining variants."""
    runs_dir = tmp_path / "runs"

    # Without --val-fold and without --defer-eval, DWIE (no dev.json) must raise clearly.
    common_all = _common_args(ext_env, "dwie", runs_dir=runs_dir)
    with pytest.raises(ValueError, match="has no dev.json"):
        run_cli(
            monkeypatch,
            "train",
            *common_all,
            "--variant", "atlop_orig",
            "--output-dir", tmp_path / "should_fail",
        )

    # Full 5-fold training with --defer-eval succeeds cleanly.
    defer_dir = tmp_path / "dwie_defer"
    run_cli(
        monkeypatch,
        "train",
        *common_all,
        "--variant", "atlop_orig",
        "--defer-eval",
        "--output-dir", defer_dir,
    )
    assert experiment.read_json(defer_dir / "config.json")["train_docs"] == 15
    assert experiment.read_json(defer_dir / "metrics.json")["eval_split"] is None

    # Held-out fold 0 validation: train on folds 1..4 (12 docs), validate on fold 0 (3 docs).
    common_vf0 = _common_args(ext_env, "dwie", runs_dir=runs_dir, val_fold=0)
    orig_dir = tmp_path / "dwie_vf0_orig"
    run_cli(
        monkeypatch,
        "train",
        *common_vf0,
        "--variant", "atlop_orig",
        "--output-dir", orig_dir,
        "--save-update", "1",
    )
    orig_cfg = experiment.read_json(orig_dir / "config.json")
    assert orig_cfg["train_docs"] == 12
    assert orig_cfg["revised_train_docs"] == 0
    orig_metrics = experiment.read_json(orig_dir / "metrics.json")
    assert orig_metrics["eval_split"] == "dwie_val_fold_0"
    assert orig_metrics["revised_only_doc_count"] == 3
    assert orig_metrics["revised_only_support"] > 0
    assert orig_metrics["revised_only_recall"] is not None

    # Train 4-fold audit teachers (folds 1..4 only; fold 0 never cached/touched).
    warm_start = orig_dir / "warm_start.pt"
    imp_dir = tmp_path / "dwie_vf0_imp"
    run_cli(
        monkeypatch,
        "train-audit-teachers",
        *common_vf0,
        "--init-checkpoint", warm_start,
        "--output-dir", imp_dir,
    )
    assert not (imp_dir / "docs" / "0.npz").exists()
    assert (imp_dir / "docs" / "1.npz").is_file()

    # Verify remaining variants on DWIE val-fold 0.
    for variant, extra in (
        ("atlop_oracle", []),
        ("atlop_oracle_atgl", ["--atgl-alpha", "8.0"]),
        ("direct_mix", []),
        ("oversample_downweight", ["--neg-weight", "0.5"]),
        ("finetune", ["--init-checkpoint", warm_start]),
        ("nndr_atgl", [
            "--init-checkpoint", warm_start,
            "--imputer-dir", imp_dir,
            "--atgl-alpha", "8.0",
            "--lambda-g", "0.5",
        ]),
    ):
        out = tmp_path / f"dwie_{variant}"
        run_cli(
            monkeypatch,
            "train",
            *common_vf0,
            "--variant", variant,
            "--output-dir", out,
            *extra,
        )
        assert (out / "best.pt").is_file()
        m = experiment.read_json(out / "metrics.json")
        assert m["eval_split"] == "dwie_val_fold_0"
        assert m["updates"] == 2

    # Verify eval-dev on frozen checkpoint matches training dev score.
    eval_out = tmp_path / "eval_dev_out"
    run_cli(
        monkeypatch,
        "eval-dev",
        "--corpus", "dwie",
        "--mechanism", "structured",
        "--rho", "0.5",
        "--mask-seed", "1337",
        "--val-fold", "0",
        "--data-root", ext_env.data_root,
        "--device", "cpu",
        "--checkpoint", orig_dir / "best.pt",
        "--output-dir", eval_out,
    )
    eval_metrics = experiment.read_json(eval_out / "metrics.json")
    assert eval_metrics["f1"] == pytest.approx(orig_metrics["f1"])
    assert (eval_out / "dev_predictions.json").is_file()
