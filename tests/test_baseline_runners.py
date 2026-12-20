"""End-to-end CPU tests for P³M, CAST, LogicST runners and active-audit manifests."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from scripts import run as main_run
from scripts import run_baselines
from src import baseline_runners as runners
from src import train as experiment
from src.baselines.p3m import P3MModel
from src.model import ATLOPModel


def _run_baselines_cli(args):
    return run_baselines.main([str(item) for item in args])


def _run_main_cli(monkeypatch, args):
    monkeypatch.setattr("sys.argv", ["run.py", *[str(item) for item in args]])
    main_run.main()


def _make_doc(doc_id, fold, *, orig_labels, rev_labels, extra_sent=False):
    sents = [["a", "b", "c"], ["c", "b", "a"]] if extra_sent else [["a", "b", "c"]]
    vertex_set = [
        [{"name": "a", "sent_id": 0, "pos": [0, 1]}],
        [{"name": "b", "sent_id": 0, "pos": [1, 2]}],
        [{"name": "c", "sent_id": 1 if extra_sent else 0, "pos": [2, 3]}],
    ]
    return {
        "doc_id": doc_id,
        "fold": fold,
        "title": f"doc_{doc_id}",
        "sents": sents,
        "vertexSet": vertex_set,
        "orig_labels": orig_labels,
        "rev_labels": rev_labels,
    }


@pytest.fixture(scope="module")
def synthetic_env(tmp_path_factory):
    """Build a tiny CPU-only BERT fixture with 32 paired docs (30 train pool + 2 paid dev)
    and a synthetic dev_clean_499 split so score_predictions executes end-to-end.
    """
    root = tmp_path_factory.mktemp("baseline_runners")
    backbone = root / "tiny_bert"
    backbone.mkdir()
    vocab = backbone / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n*\na\nb\nc\n", encoding="utf-8")
    BertTokenizer(str(vocab)).save_pretrained(backbone)
    BertModel(
        BertConfig(
            vocab_size=9,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            hidden_dropout_prob=0.2,
            attention_probs_dropout_prob=0.2,
        )
    ).save_pretrained(backbone)

    rel2id = {"Na": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4}
    # 30 training pool docs across 5 folds (6 docs/fold -> 2 docs per low/mid/high stratum)
    # plus 2 paid dev docs (doc_ids 30, 31).
    # Include repeating inverse/symmetric/composition patterns so LogicST mines real rules.
    docs = []
    for i in range(32):
        fold = i % 5
        orig = [
            {"h": 0, "t": 1, "r": "P1"},
            {"h": 1, "t": 0, "r": "P2"},
            {"h": 1, "t": 2, "r": "P3"},
            {"h": 2, "t": 1, "r": "P3"},
            {"h": 0, "t": 2, "r": "P4"},
        ] if i % 2 == 0 else [
            {"h": 0, "t": 1, "r": "P1"},
        ]
        # Revised labels add omitted relations on odd docs and modify even docs.
        rev = list(orig) + [{"h": 2, "t": 0, "r": "P2"}]
        docs.append(
            _make_doc(i, fold, orig_labels=orig, rev_labels=rev, extra_sent=(i % 3 == 0))
        )

    paid_dev_ids = [30, 31]
    train_pool_ids = list(range(30))
    # Standard 5-fold uniform audit manifest (budget 0.20 -> 10 docs = 2 per fold, pi_d=2/6).
    folds_02 = []
    audited_02 = []
    for fold in range(5):
        fold_ids = [i for i in train_pool_ids if i % 5 == fold]
        chosen = fold_ids[:2]
        audited_02.extend(chosen)
        folds_02.append(
            {
                "fold": fold,
                "N_k": len(fold_ids),
                "n_k": len(chosen),
                "pi_d": len(chosen) / len(fold_ids),
                "doc_ids": chosen,
            }
        )
    audit_manifests = {
        "audit_split_dev": {
            "paid_dev_ids": paid_dev_ids,
            "train_pool_ids": train_pool_ids,
            "seeds": {
                "1337": {
                    "0.20": {
                        "available": True,
                        "n_total": len(audited_02) + len(paid_dev_ids),
                        "n_train": len(audited_02),
                        "doc_ids": sorted(audited_02),
                        "folds": folds_02,
                    }
                }
            },
        },
        "zero_extra_dev": {
            "paid_dev_ids": [],
            "train_pool_ids": list(range(32)),
            "seeds": {
                "1337": {
                    "0.20": {
                        "available": True,
                        "n_total": 10,
                        "n_train": 10,
                        "doc_ids": sorted(audited_02),
                        "folds": folds_02,
                    }
                }
            },
        },
    }

    dev_clean = [
        {
            "title": f"dev_clean_{j}",
            "sents": [["a", "b", "c"], ["c", "b", "a"]],
            "vertexSet": [
                [{"name": "a", "sent_id": 0, "pos": [0, 1]}],
                [{"name": "b", "sent_id": 0, "pos": [1, 2]}],
                [{"name": "c", "sent_id": 1, "pos": [2, 3]}],
            ],
            "labels": [
                {"h": 0, "t": 1, "r": "P1", "evidence": [0]},
                {"h": 0, "t": 2, "r": "P4", "evidence": [0, 1]},
            ],
        }
        for j in range(3)
    ]
    dev_orig_aligned = [
        {
            "title": doc["title"],
            "sents": doc["sents"],
            "vertexSet": doc["vertexSet"],
            "orig_labels": [{"h": 0, "t": 1, "r": "P1"}],
            "rev_labels": doc["labels"],
        }
        for doc in dev_clean
    ]

    data_dir = root / "data"
    experiment.save_json(data_dir / "rel2id.json", rel2id)
    experiment.save_json(data_dir / "paired_train.json", docs)
    experiment.save_json(data_dir / "audit_manifests.json", audit_manifests)
    experiment.save_json(data_dir / "dev_clean.json", dev_clean)
    experiment.save_json(data_dir / "dev_orig_aligned.json", dev_orig_aligned)
    experiment.save_json(data_dir / "train_facts_orig.json", [])
    experiment.save_json(data_dir / "train_facts_distant.json", [])
    experiment.save_json(
        data_dir / "manifest.json",
        {"train_relation_freqs": {"P1": 30, "P2": 15, "P3": 15, "P4": 15}},
    )

    def tiny_atlop(args, relations):
        return ATLOPModel(
            args.model_name_or_path,
            num_labels=len(relations),
            emb_size=8,
            block_size=4,
            grad_checkpointing=args.grad_checkpointing,
        ).to(torch.device(args.device))

    def tiny_p3m(args, relations):
        return P3MModel(
            args.model_name_or_path,
            num_labels=len(relations),
            emb_size=8,
            block_size=4,
            dropout_rate=getattr(args, "dropout_rate", 0.2),
            grad_checkpointing=args.grad_checkpointing,
        ).to(torch.device(args.device))

    common = [
        "--data-dir", data_dir,
        "--runs-dir", root / "runs",
        "--model-name-or-path", backbone,
        "--dev-track", "audit_split_dev",
        "--device", "cpu",
        "--no-bf16",
        "--no-grad-checkpointing",
        "--max-seq-length", 32,
        "--max-updates", 2,
        "--grad-accum", 1,
        "--seed", 1337,
    ]
    warm_start = root / "runs" / "atlop_orig" / "warm_start.pt"

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(experiment, "new_model", tiny_atlop)
            _run_main_cli(
                patch,
                [
                    "train", *common,
                    "--variant", "atlop_orig",
                    "--defer-eval",
                    "--output-dir", warm_start.parent,
                    "--save-update", 1,
                ],
            )
        yield SimpleNamespace(
            root=root,
            data_dir=data_dir,
            docs=docs,
            rel2id=rel2id,
            backbone=backbone,
            warm_start=warm_start,
            audited_02=set(audited_02),
            paid_dev_ids=set(paid_dev_ids),
            common=common,
            tiny_atlop=tiny_atlop,
            tiny_p3m=tiny_p3m,
        )
    finally:
        torch.set_num_threads(threads)


def _patch_tiny_models(monkeypatch, env):
    monkeypatch.setattr(runners, "new_atlop_model", env.tiny_atlop)
    monkeypatch.setattr(runners, "new_p3m_model", env.tiny_p3m)


def _mutate_unaudited_revisions(env):
    """Mutate rev_labels on every unaudited training pool document (leaving audited & paid dev intact)."""
    mutated = []
    for doc in env.docs:
        doc_id = doc["doc_id"]
        if doc_id not in env.audited_02 and doc_id not in env.paid_dev_ids:
            mutated.append(
                dict(
                    doc,
                    rev_labels=[
                        {"h": 0, "t": 1, "r": "P4"},
                        {"h": 1, "t": 2, "r": "P2"},
                        {"h": 2, "t": 0, "r": "P3"},
                    ],
                )
            )
        else:
            mutated.append(doc)
    return mutated


def _assert_standard_artifacts(out_dir, expected_variant, expected_audited_count, *, check_clean=True):
    for filename in ("config.json", "history.json", "best.pt", "metrics.json", "dev_predictions.json"):
        assert (out_dir / filename).is_file(), f"Missing {filename}"
    config = experiment.read_json(out_dir / "config.json")
    assert config["variant"] == expected_variant
    assert config["audited_train_docs"] == expected_audited_count
    assert config["revised_train_docs"] == expected_audited_count
    history = experiment.read_json(out_dir / "history.json")
    assert len(history) >= 1 and "dev" in history[-1]
    metrics = experiment.read_json(out_dir / "metrics.json")
    assert metrics["eval_split"] == "audit_split_dev"
    assert metrics["updates"] == 2
    assert "f1" in metrics and "ign_f1_orig" in metrics and "ign_f1_distant" in metrics
    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt["config"]["variant"] == expected_variant
    if check_clean:
        assert "dev_clean_499" in metrics
        assert metrics["dev_clean_499"]["eval_split"] == "dev_clean_499"
        assert "f1" in metrics["dev_clean_499"]
        assert (out_dir / "dev_clean_499_predictions.json").is_file()
        assert (out_dir / "dev_clean_499" / "metrics.json").is_file()


def _assert_bit_identical_checkpoints(path_a, path_b):
    ckpt_a = torch.load(path_a, map_location="cpu", weights_only=True)
    ckpt_b = torch.load(path_b, map_location="cpu", weights_only=True)
    assert ckpt_a["model"].keys() == ckpt_b["model"].keys()
    for key in ckpt_a["model"]:
        assert torch.equal(ckpt_a["model"][key], ckpt_b["model"][key]), f"Mismatch in {key}"


def test_p3m_zero_budget_paired_budget_and_isolation(synthetic_env, monkeypatch, tmp_path):
    _patch_tiny_models(monkeypatch, synthetic_env)

    # 0% budget from scratch
    out_zero = tmp_path / "p3m_0"
    _run_baselines_cli(
        ["p3m", *synthetic_env.common, "--budget", 0.0, "--output-dir", out_zero, "--eval-dev-clean"]
    )
    _assert_standard_artifacts(out_zero, "p3m", 0)
    cfg0 = experiment.read_json(out_zero / "config.json")
    assert cfg0["init_checkpoint_sha256"] is None
    assert len(cfg0["observed_prior"]) == 4 and len(cfg0["clean_prior"]) == 4

    # Matched paired budget (0.20) warm-started from warm_start.pt
    out_paired = tmp_path / "p3m_paired"
    paired_args = [
        "p3m", *synthetic_env.common,
        "--budget", 0.20,
        "--init-checkpoint", synthetic_env.warm_start,
        "--output-dir", out_paired,
        "--eval-dev-clean",
    ]
    _run_baselines_cli(paired_args)
    _assert_standard_artifacts(out_paired, "p3m", len(synthetic_env.audited_02))
    cfg_p = experiment.read_json(out_paired / "config.json")
    assert cfg_p["init_checkpoint_sha256"] == experiment.file_digest(synthetic_env.warm_start)

    # Verify standalone `eval` CLI on saved P³M checkpoint
    eval_out = tmp_path / "p3m_eval_clean"
    eval_metrics = _run_baselines_cli(
        [
            "eval",
            "--data-dir", synthetic_env.data_dir,
            "--checkpoint", out_paired / "best.pt",
            "--eval-split", "dev_clean_499",
            "--device", "cpu",
            "--output-dir", eval_out,
        ]
    )
    assert eval_metrics["f1"] == pytest.approx(
        experiment.read_json(out_paired / "metrics.json")["dev_clean_499"]["f1"]
    )

    # Strict audit budget isolation: mutating unaudited rev_labels must NOT change anything.
    out_mutated = tmp_path / "p3m_paired_mutated"
    experiment.save_json(synthetic_env.data_dir / "paired_train.json", _mutate_unaudited_revisions(synthetic_env))
    try:
        _run_baselines_cli(
            [
                "p3m", *synthetic_env.common,
                "--budget", 0.20,
                "--init-checkpoint", synthetic_env.warm_start,
                "--output-dir", out_mutated,
                "--eval-dev-clean",
            ]
        )
    finally:
        experiment.save_json(synthetic_env.data_dir / "paired_train.json", synthetic_env.docs)

    _assert_bit_identical_checkpoints(out_paired / "best.pt", out_mutated / "best.pt")
    assert experiment.read_json(out_paired / "history.json") == experiment.read_json(out_mutated / "history.json")
    assert (
        experiment.read_json(out_paired / "config.json")["clean_prior"]
        == experiment.read_json(out_mutated / "config.json")["clean_prior"]
    )


def test_cast_zero_budget_paired_budget_and_isolation(synthetic_env, monkeypatch, tmp_path):
    _patch_tiny_models(monkeypatch, synthetic_env)

    # 0% budget
    out_zero = tmp_path / "cast_0"
    _run_baselines_cli(
        [
            "cast", *synthetic_env.common,
            "--budget", 0.0,
            "--cast-rounds", 2,
            "--cast-student-updates", 1,
            "--output-dir", out_zero,
            "--eval-dev-clean",
        ]
    )
    _assert_standard_artifacts(out_zero, "cast", 0)
    cfg0 = experiment.read_json(out_zero / "config.json")
    assert len(cfg0["cast_round_summaries"]) == 2
    assert cfg0["cast_round_summaries"][0]["rate_source"] == "permitted_dev:audit_split_dev"

    # Matched paired budget (0.20) warm-started from warm_start.pt
    out_paired = tmp_path / "cast_paired"
    _run_baselines_cli(
        [
            "cast", *synthetic_env.common,
            "--budget", 0.20,
            "--cast-rounds", 2,
            "--cast-student-updates", 1,
            "--init-checkpoint", synthetic_env.warm_start,
            "--output-dir", out_paired,
            "--eval-dev-clean",
        ]
    )
    _assert_standard_artifacts(out_paired, "cast", len(synthetic_env.audited_02))
    cfg_p = experiment.read_json(out_paired / "config.json")
    assert cfg_p["cast_round_summaries"][0]["rate_source"] == "oof_audited_ht"

    # Strict audit budget isolation
    out_mutated = tmp_path / "cast_paired_mutated"
    experiment.save_json(synthetic_env.data_dir / "paired_train.json", _mutate_unaudited_revisions(synthetic_env))
    try:
        _run_baselines_cli(
            [
                "cast", *synthetic_env.common,
                "--budget", 0.20,
                "--cast-rounds", 2,
                "--cast-student-updates", 1,
                "--init-checkpoint", synthetic_env.warm_start,
                "--output-dir", out_mutated,
                "--eval-dev-clean",
            ]
        )
    finally:
        experiment.save_json(synthetic_env.data_dir / "paired_train.json", synthetic_env.docs)

    _assert_bit_identical_checkpoints(out_paired / "best.pt", out_mutated / "best.pt")
    assert experiment.read_json(out_paired / "history.json") == experiment.read_json(out_mutated / "history.json")


def test_logicst_zero_budget_paired_budget_and_isolation(synthetic_env, monkeypatch, tmp_path):
    _patch_tiny_models(monkeypatch, synthetic_env)

    # 0% budget
    out_zero = tmp_path / "logicst_0"
    _run_baselines_cli(
        [
            "logicst", *synthetic_env.common,
            "--budget", 0.0,
            "--min-rule-support", 2,
            "--min-rule-confidence", 0.5,
            "--output-dir", out_zero,
            "--eval-dev-clean",
        ]
    )
    _assert_standard_artifacts(out_zero, "logicst", 0)
    cfg0 = experiment.read_json(out_zero / "config.json")
    assert cfg0["num_rules"] > 0
    hist0 = experiment.read_json(out_zero / "history.json")
    assert hist0[-1]["logic_diagnosis"]["diagnosed"] is True

    # Matched paired budget (0.20) warm-started from warm_start.pt
    out_paired = tmp_path / "logicst_paired"
    _run_baselines_cli(
        [
            "logicst", *synthetic_env.common,
            "--budget", 0.20,
            "--min-rule-support", 2,
            "--min-rule-confidence", 0.5,
            "--init-checkpoint", synthetic_env.warm_start,
            "--output-dir", out_paired,
            "--eval-dev-clean",
        ]
    )
    _assert_standard_artifacts(out_paired, "logicst", len(synthetic_env.audited_02))
    cfg_p = experiment.read_json(out_paired / "config.json")
    assert cfg_p["num_rules"] > 0

    # Strict audit budget isolation
    out_mutated = tmp_path / "logicst_paired_mutated"
    experiment.save_json(synthetic_env.data_dir / "paired_train.json", _mutate_unaudited_revisions(synthetic_env))
    try:
        _run_baselines_cli(
            [
                "logicst", *synthetic_env.common,
                "--budget", 0.20,
                "--min-rule-support", 2,
                "--min-rule-confidence", 0.5,
                "--init-checkpoint", synthetic_env.warm_start,
                "--output-dir", out_mutated,
                "--eval-dev-clean",
            ]
        )
    finally:
        experiment.save_json(synthetic_env.data_dir / "paired_train.json", synthetic_env.docs)

    _assert_bit_identical_checkpoints(out_paired / "best.pt", out_mutated / "best.pt")
    assert experiment.read_json(out_paired / "history.json") == experiment.read_json(out_mutated / "history.json")
    assert (
        experiment.read_json(out_paired / "config.json")["num_rules"]
        == experiment.read_json(out_mutated / "config.json")["num_rules"]
    )


def test_build_active_manifests_properties_compatibility_and_zero_leakage(
    synthetic_env, monkeypatch, tmp_path
):
    _patch_tiny_models(monkeypatch, synthetic_env)

    # 32 total docs (2 paid dev + 30 train pool across 5 folds x 3 strata = 15 cells of size 2).
    # 0.01 -> unavailable under audit_split_dev.
    # 0.55 -> int(32 * 0.55) = 17, n_train = 15 (exactly 1 per cell -> pi_d = 0.5).
    # 0.75 -> int(32 * 0.75) = 24, n_train = 22 (pi_d in [0.5, 1.0]).
    out_a = tmp_path / "manifests_orig"
    build_args = [
        "build-active-manifests",
        "--data-dir", synthetic_env.data_dir,
        "--checkpoint", synthetic_env.warm_start,
        "--dev-track", "audit_split_dev",
        "--device", "cpu",
        "--budgets", "0.01", "0.55", "0.75",
        "--seeds", "1337", "2027",
        "--mc-passes", 3,
        "--pi-min", 0.4,
        "--output-dir", out_a,
    ]
    _run_baselines_cli(build_args)

    active_path = out_a / "active_ht_manifest.json"
    doremi_path = out_a / "doremi_manifest.json"
    scores_path = out_a / "doc_scores.json"
    assert active_path.is_file() and doremi_path.is_file() and scores_path.is_file()

    active = experiment.read_json(active_path)["audit_split_dev"]
    doremi = experiment.read_json(doremi_path)["audit_split_dev"]
    scores = experiment.read_json(scores_path)

    # Paid dev strictly excluded from scored pool and selection.
    assert set(active["paid_dev_ids"]) == synthetic_env.paid_dev_ids
    assert set(active["train_pool_ids"]) == set(range(30))
    assert len(scores["scores"]) == 30
    assert not (synthetic_env.paid_dev_ids & {row["doc_id"] for row in scores["scores"]})

    # Verify active_ht invariants across seeds & budgets.
    for seed_str in ("1337", "2027"):
        entries_ht = active["seeds"][seed_str]
        entries_do = doremi["seeds"][seed_str]
        assert entries_ht["0.01"]["available"] is False
        assert entries_ht["0.01"]["doc_ids"] == []
        assert entries_do["0.01"]["available"] is False
        assert entries_do["0.01"]["doc_ids"] == []

        prev = set()
        for bkey, expected_n in (("0.55", 15), ("0.75", 22)):
            e_ht = entries_ht[bkey]
            e_do = entries_do[bkey]
            assert e_ht["available"] is True and e_do["available"] is True
            assert e_ht["n_train"] == expected_n == len(e_ht["doc_ids"])
            assert e_do["n_train"] == expected_n == len(e_do["doc_ids"])
            assert prev <= set(e_ht["doc_ids"])
            prev = set(e_ht["doc_ids"])

            # All inclusion probabilities satisfy pi_min <= pi_d <= 1 and exact HT sums.
            pis = e_ht["pi_d"]
            assert len(pis) == 30
            assert all(0.4 <= v <= 1.0 for v in pis.values())
            assert e_ht["pi_min"] == pytest.approx(min(pis.values()))
            assert sum(pis.values()) == pytest.approx(expected_n)
            assert sum(e_ht["w_d"][str(d)] for d in e_ht["doc_ids"]) == pytest.approx(30.0)
            assert len(e_ht["fold_strata"]) == 5

            # DOREMI deterministic selection bias: unselected pool docs have pi_d = 0.
            assert e_do["zero_inclusion_count"] == 30 - expected_n
            assert sum(1 for v in e_do["pi_d"].values() if v == 1.0) == expected_n
            assert sum(1 for v in e_do["pi_d"].values() if v == 0.0) == 30 - expected_n

    # Verify 100% compatibility with src.train.training_pool() for BOTH active_ht & doremi!
    for manifest_file, expected_design in ((active_path, "active_ht"), (doremi_path, "doremi")):
        compat_dir = tmp_path / f"compat_{expected_design}"
        compat_dir.mkdir()
        experiment.save_json(compat_dir / "paired_train.json", synthetic_env.docs)
        compat_dir.joinpath("audit_manifests.json").write_text(
            manifest_file.read_text(encoding="utf-8"), encoding="utf-8",
        )
        compat_args = SimpleNamespace(
            data_dir=compat_dir,
            dev_track="audit_split_dev",
            audit_seed=1337,
            budget=0.75,
        )
        visible_docs, probs = experiment.training_pool(compat_args, "dr_atloss")
        assert len(visible_docs) == 30
        assert len(probs) == 22
        assert all(0 < pi <= 1 for pi in probs.values())
        if expected_design == "active_ht":
            expected_pi = active["seeds"]["1337"]["0.75"]["pi_d"]
            for doc_id, pi in probs.items():
                assert pi == pytest.approx(expected_pi[str(doc_id)])

    # Verify baseline runner accepts --manifest-path pointing to active_ht_manifest.json
    out_p3m_active = tmp_path / "p3m_active_ht"
    _run_baselines_cli(
        [
            "p3m", *synthetic_env.common,
            "--manifest-path", active_path,
            "--budget", 0.75,
            "--output-dir", out_p3m_active,
        ]
    )
    _assert_standard_artifacts(out_p3m_active, "p3m", 22, check_clean=False)

    # ZERO LABEL LEAKAGE TEST: mutate EVERY SINGLE document's rev_labels in paired_train.json!
    # Output manifests & doc_scores must be 100% byte-for-byte identical.
    out_b = tmp_path / "manifests_mutated_all_rev"
    mutated_all = [
        dict(doc, rev_labels=[{"h": 2, "t": 1, "r": "P4"}, {"h": 1, "t": 0, "r": "P3"}])
        for doc in synthetic_env.docs
    ]
    experiment.save_json(synthetic_env.data_dir / "paired_train.json", mutated_all)
    try:
        _run_baselines_cli(
            [
                "build-active-manifests",
                "--data-dir", synthetic_env.data_dir,
                "--checkpoint", synthetic_env.warm_start,
                "--dev-track", "audit_split_dev",
                "--device", "cpu",
                "--budgets", "0.01", "0.55", "0.75",
                "--seeds", "1337", "2027",
                "--mc-passes", 3,
                "--pi-min", 0.4,
                "--output-dir", out_b,
            ]
        )
    finally:
        experiment.save_json(synthetic_env.data_dir / "paired_train.json", synthetic_env.docs)

    assert (out_a / "active_ht_manifest.json").read_text(encoding="utf-8") == (
        out_b / "active_ht_manifest.json"
    ).read_text(encoding="utf-8")
    assert (out_a / "doremi_manifest.json").read_text(encoding="utf-8") == (
        out_b / "doremi_manifest.json"
    ).read_text(encoding="utf-8")
    assert (out_a / "doc_scores.json").read_text(encoding="utf-8") == (
        out_b / "doc_scores.json"
    ).read_text(encoding="utf-8")

    # Reject any checkpoint that saw revised training labels.
    bad_ckpt = torch.load(synthetic_env.warm_start, map_location="cpu", weights_only=True)
    bad_ckpt = copy.deepcopy(bad_ckpt)
    bad_ckpt["config"]["revised_train_docs"] = 1
    bad_path = tmp_path / "leaked_warm_start.pt"
    torch.save(bad_ckpt, bad_path)
    with pytest.raises(ValueError, match="zero revised training docs"):
        _run_baselines_cli(
            [
                "build-active-manifests",
                "--data-dir", synthetic_env.data_dir,
                "--checkpoint", bad_path,
                "--dev-track", "audit_split_dev",
                "--device", "cpu",
                "--budgets", "0.55",
                "--seeds", "1337",
                "--mc-passes", 3,
                "--output-dir", tmp_path / "should_fail",
            ]
        )
