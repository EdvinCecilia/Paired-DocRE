import gzip
import json

import pytest
import torch

from scripts import prepare
from src.data import DocREDataset, collate_docre, load_rel2id


REL2ID = {"Na": 0, "P1": 1, "P2": 2}


class Tokenizer:
    pad_token_id = 99
    vocab = {"*": 1, "Al": 2, "##ice": 3, "met": 4, "Bob": 5, "here": 6}

    def tokenize(self, word):
        return ["Al", "##ice"] if word == "Alice" else [word]

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[token] for token in tokens]

    def build_inputs_with_special_tokens(self, ids):
        return [101, *ids, 102]


def mention(name, sent, start, end):
    return {"name": name, "sent_id": sent, "pos": [start, end], "type": "PER"}


def triple(h, t, r, evidence=(0,)):
    return {"h": h, "t": t, "r": r, "evidence": list(evidence)}


def sample_doc():
    return {
        "doc_id": 42,
        "title": "Sample",
        "sents": [["Alice", "met", "Bob"], ["Bob", "here"]],
        "vertexSet": [
            [mention("Alice", 0, 0, 1)],
            [mention("Bob", 0, 2, 3), mention("Bob", 1, 0, 1)],
            [mention("here", 1, 1, 2)],
        ],
        "orig_labels": [triple(0, 1, "P1"), triple(0, 1, "P2")],
        "rev_labels": [triple(2, 1, "P2")],
    }


def test_load_rel2id(tmp_path):
    path = tmp_path / "rel2id.json"
    path.write_text(json.dumps(REL2ID))
    assert load_rel2id(path) == REL2ID
    path.write_text('{"Na": 0, "P1": 2}')
    with pytest.raises(ValueError, match="contiguous"):
        load_rel2id(path)


def test_dataset_atlop_offsets_pair_order_multilabel_and_metadata():
    data = DocREDataset([sample_doc()], Tokenizer(), REL2ID)
    assert len(data) == 1
    sample = data[0]
    assert sample["input_ids"] == [101, 1, 2, 3, 1, 4, 1, 5, 1, 1, 5, 1, 1, 6, 1, 102]
    assert sample["entity_pos"] == [[(0, 4)], [(5, 8), (8, 11)], [(11, 14)]]
    assert sample["hts"] == [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    assert sample["num_pairs"] == 6
    assert sample["orig_labels"].dtype == torch.float32
    assert sample["orig_labels"].tolist() == [[0, 1, 1]] + [[1, 0, 0]] * 5
    assert sample["rev_labels"].tolist() == [[1, 0, 0]] * 5 + [[0, 0, 1]]
    assert sample["pair_meta"][:2] == [
        dict(min_sent_dist=0, cooccur=True, h_mentions=1, t_mentions=2, doc_sents=2),
        dict(min_sent_dist=1, cooccur=False, h_mentions=1, t_mentions=1, doc_sents=2),
    ]


def test_label_visibility_truncation_and_padding():
    doc = sample_doc()
    short = dict(title="Short", sents=[["Bob"]], vertexSet=[[mention("Bob", 0, 0, 1)]],
                 labels=[])
    orig, empty = DocREDataset([doc, short], Tokenizer(), REL2ID, "orig", max_seq_length=8)
    assert orig["entity_pos"] == [[(0, 4)], [], []]
    assert orig["rev_labels"] is None
    assert empty["orig_labels"].shape == (0, 3)
    batch = collate_docre([orig, empty])
    assert batch["input_ids"].tolist()[1] == [101, 1, 5, 1, 102, 99, 99, 99]
    assert batch["attention_mask"].tolist() == [[1] * 8, [1] * 5 + [0] * 3]
    assert batch["doc_ids"] == [42, 1]
    assert batch["titles"] == ["Sample", "Short"]
    assert batch["num_pairs"] == [6, 0]
    assert batch["rev_labels"] == [None, None]
    assert batch["pair_meta"][0] == orig["pair_meta"]
    revised = DocREDataset([dict(short, labels=[])], Tokenizer(), REL2ID, "rev")[0]
    assert revised["orig_labels"] is None
    assert revised["rev_labels"].shape == (0, 3)


def test_each_mention_has_markers_even_when_boundaries_overlap():
    doc = {
        "title": "Shared boundary", "sents": [["Alice", "met"]],
        "vertexSet": [[mention("Alice met", 0, 0, 2)], [mention("Alice", 0, 0, 1)]],
    }
    sample = DocREDataset([doc], Tokenizer(), REL2ID)[0]
    assert sample["input_ids"] == [101, 1, 1, 2, 3, 1, 4, 1, 102]
    assert sample["entity_pos"] == [[(0, 7)], [(1, 5)]]


def test_training_and_dev_remap_in_opposite_directions():
    doc = sample_doc()
    first, second, third = doc["vertexSet"]
    orig = dict(doc, labels=[triple(0, 1, "P1"), triple(0, 1, "P1", (1,))])
    rev = dict(doc, vertexSet=[third, first + first, second], labels=[triple(0, 1, "P2")])
    paired, rejected, validation = prepare.pair_training([orig], [rev], REL2ID)
    assert not rejected
    assert paired[0]["vertexSet"] == orig["vertexSet"]
    assert paired[0]["orig_labels"] == [triple(0, 1, "P1", (0, 1))]
    assert paired[0]["rev_labels"] == [triple(2, 0, "P2")]
    assert validation["duplicate_orig_triples"] == 1
    aligned, = prepare.align_dev([orig], [rev], REL2ID)
    assert aligned["vertexSet"] == rev["vertexSet"]
    assert aligned["orig_labels"] == [triple(1, 2, "P1", (0, 1))]
    assert aligned["rev_labels"] == rev["labels"]
    assert prepare.train_facts(paired, "orig_labels") == {("Alice", "Bob", "P1")}


@pytest.mark.parametrize("kind", ["split", "merge", "duplicate_cluster"])
def test_alignment_rejections(kind):
    doc = sample_doc()
    _, first, _ = doc["vertexSet"]
    joined = dict(doc, vertexSet=[first], labels=[])
    divided = dict(doc, vertexSet=[[first[0]], [first[1]]], labels=[triple(0, 1, "P1")])
    duplicated = dict(doc, vertexSet=[first, first], labels=[triple(0, 1, "P1")])
    sides = {
        "split": (joined, divided), "merge": (divided, joined),
        "duplicate_cluster": (duplicated, duplicated),
    }
    mapping, diagnostic = prepare.strict_alignment(*sides[kind])
    assert mapping is None
    component, = diagnostic["components"]
    assert component["kind"] == kind
    assert not component["orig_only_spans"]
    assert not component["rev_only_spans"]
    assert diagnostic["signature_multiset_changed"] == (kind != "duplicate_cluster")
    if kind == "duplicate_cluster":
        assert diagnostic["duplicate_orig_cluster_ids"] == [0, 1]


def test_streaming_gzip_and_sealed_projection(tmp_path, monkeypatch):
    docs = [{"sents": [["é", chr(34) + "}"]], "title": "x", "labels": ["unselected"]}]
    encoded = json.dumps(docs, ensure_ascii=False, indent=2).encode()
    gz = tmp_path / "docs.json.gz"
    gz.write_bytes(gzip.compress(encoded))
    assert list(prepare.iter_gzip_docs(gz, chunk_size=4)) == docs

    sealed = tmp_path / "sealed.json"
    sealed.write_bytes(encoded)
    loads = json.loads
    seen = []

    def decode_sentences(payload):
        value = loads(payload)
        seen.append(value)
        assert value == docs[0]["sents"]
        return value

    monkeypatch.setattr(prepare.json, "loads", decode_sentences)
    assert list(prepare.sealed_text_hashes(sealed)) == [prepare.text_sha256(docs[0]["sents"])]
    assert seen == [docs[0]["sents"]]


def test_audit_folds_are_nested_and_share_paid_dev_ids():
    paired = [{"doc_id": item, "fold": item % 5} for item in range(2924)]
    manifests = prepare.build_audit_manifests(paired)
    assert manifests == prepare.build_audit_manifests(paired)
    for track, totals in [("zero_extra_dev", [29, 58, 146, 292, 584]),
                          ("audit_split_dev", [0, 0, 117, 263, 555])]:
        protocol = manifests[track]
        pool = set(protocol["train_pool_ids"])
        paid = set(protocol["paid_dev_ids"])
        assert len(paid) == (29 if track == "audit_split_dev" else 0)
        assert len(pool) + len(paid) == 2924 and not pool & paid
        assert set(protocol["seeds"]) == set(map(str, prepare.SEEDS))
        for seed in protocol["seeds"].values():
            previous = [set() for _ in range(5)]
            for budget, n_train in zip(prepare.BUDGETS, totals):
                manifest = seed[budget]
                assert manifest["n_train"] == n_train
                assert len(manifest["doc_ids"]) == n_train
                assert manifest["available"] == bool(n_train)
                quotas = [fold["n_k"] for fold in manifest["folds"]]
                assert max(quotas) - min(quotas) <= 1
                for fold in manifest["folds"]:
                    index = fold["fold"]
                    ids = set(fold["doc_ids"])
                    assert len(ids) == fold["n_k"]
                    assert previous[index] <= ids <= pool
                    assert all(item % 5 == index for item in ids)
                    assert fold["N_k"] == sum(item % 5 == index for item in pool)
                    assert fold["pi_d"] == fold["n_k"] / fold["N_k"]
                    previous[index] = ids
