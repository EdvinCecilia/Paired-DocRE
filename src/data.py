"""Tokenize fixed entity clusters and batch DocRED documents."""

import json

import torch
from torch.utils.data import Dataset


def load_rel2id(path):
    with open(path, encoding="utf-8") as source:
        rel2id = json.load(source)
    if rel2id.get("Na") != 0 or sorted(rel2id.values()) != list(range(len(rel2id))):
        raise ValueError("Relation IDs must be contiguous with Na at index zero")
    return rel2id


def canonical_pairs(entity_count):
    return [(h, t) for h in range(entity_count) for t in range(entity_count) if h != t]


def min_sentence_distance(left, right):
    """Return the minimum gap between two sorted, nonempty sentence lists."""
    i = j = 0
    distance = abs(left[0] - right[0])
    while i < len(left) and j < len(right):
        gap = left[i] - right[j]
        if gap == 0:
            return 0
        distance = min(distance, abs(gap))
        if gap < 0:
            i += 1
        else:
            j += 1
    return distance


class DocREDataset(Dataset):
    """Keep ATLOP mention offsets relative to the input before special tokens.

    Single-version modes expose only their requested labels. A missing version
    is represented by None in the sample and the corresponding batch list.
    """

    def __init__(self, docs, tokenizer, rel2id, label_mode="paired",
                 max_seq_length=1024, entity_marker="*"):
        if label_mode not in {"orig", "rev", "paired"}:
            raise ValueError(f"Invalid label mode: {label_mode}")
        self.docs = docs
        self.tokenizer = tokenizer
        self.rel2id = rel2id
        self.label_mode = label_mode
        self.max_tokens = max_seq_length - len(tokenizer.build_inputs_with_special_tokens([]))
        if self.max_tokens < 0:
            raise ValueError("max_seq_length is smaller than the special-token count")
        self.entity_marker = entity_marker

    def __len__(self):
        return len(self.docs)

    def _encode(self, sents, entities):
        starts, ends = {}, {}
        positions = [[None] * len(cluster) for cluster in entities]
        for entity, cluster in enumerate(entities):
            for mention_id, mention in enumerate(cluster):
                sent = mention["sent_id"]
                start, end = mention["pos"]
                if not (0 <= sent < len(sents) and 0 <= start < end <= len(sents[sent])):
                    raise ValueError(f"Invalid mention span: {(sent, start, end)}")
                starts.setdefault((sent, start), []).append((end, entity, mention_id))
                ends.setdefault((sent, end - 1), []).append((start, entity, mention_id))

        tokens = []
        offsets = {}
        for sent, words in enumerate(sents):
            for index, word in enumerate(words):
                # Open outer spans first and close inner spans first.
                for _, entity, mention in sorted(starts.get((sent, index), ()), reverse=True):
                    offsets[entity, mention] = len(tokens)
                    tokens.append(self.entity_marker)
                tokens.extend(self.tokenizer.tokenize(word))
                for _, entity, mention in sorted(ends.get((sent, index), ())):
                    tokens.append(self.entity_marker)
                    if len(tokens) <= self.max_tokens:
                        positions[entity][mention] = (offsets[entity, mention], len(tokens))
                if len(tokens) >= self.max_tokens:
                    break
            if len(tokens) >= self.max_tokens:
                break

        ids = self.tokenizer.convert_tokens_to_ids(tokens[:self.max_tokens])
        return self.tokenizer.build_inputs_with_special_tokens(ids), [
            [pos for pos in cluster if pos is not None] for cluster in positions
        ]

    def _labels(self, labels, pair_indexes):
        if labels is None:
            return None
        result = torch.zeros((len(pair_indexes), len(self.rel2id)), dtype=torch.float32)
        positive = []
        for label in labels:
            relation = self.rel2id[label["r"]]
            if relation:
                positive.append((pair_indexes[label["h"], label["t"]], relation))
        if positive:
            rows, cols = zip(*positive)
            result[rows, cols] = 1.0
        result[:, 0] = ~result[:, 1:].bool().any(dim=1)
        return result

    def __getitem__(self, index):
        doc = self.docs[index]
        sents, entities = doc["sents"], doc["vertexSet"]
        input_ids, entity_pos = self._encode(sents, entities)
        hts = canonical_pairs(len(entities))
        pair_indexes = {pair: row for row, pair in enumerate(hts)}
        orig = rev = None
        if self.label_mode in {"orig", "paired"}:
            orig = doc.get("orig_labels", doc.get("labels") if self.label_mode == "orig" else None)
        if self.label_mode in {"rev", "paired"}:
            rev = doc.get("rev_labels", doc.get("labels") if self.label_mode == "rev" else None)

        sent_ids = [sorted({mention["sent_id"] for mention in cluster}) for cluster in entities]
        distances = {
            (h, t): min_sentence_distance(sent_ids[h], sent_ids[t])
            for h, t in hts if h < t
        }
        pair_meta = []
        for h, t in hts:
            distance = distances[min(h, t), max(h, t)]
            pair_meta.append({
                "min_sent_dist": distance,
                "cooccur": distance == 0,
                "h_mentions": len(entities[h]),
                "t_mentions": len(entities[t]),
                "doc_sents": len(sents),
            })
        return {
            "input_ids": input_ids,
            "entity_pos": entity_pos,
            "hts": hts,
            "orig_labels": self._labels(orig, pair_indexes),
            "rev_labels": self._labels(rev, pair_indexes),
            "doc_id": doc.get("doc_id", index),
            "title": doc["title"],
            "num_pairs": len(hts),
            "pair_meta": pair_meta,
            "pad_token_id": self.tokenizer.pad_token_id,
        }


def collate_docre(batch):
    max_length = max((len(sample["input_ids"]) for sample in batch), default=0)
    input_ids = torch.empty((len(batch), max_length), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, sample in enumerate(batch):
        ids = sample["input_ids"]
        input_ids[row].fill_(sample["pad_token_id"] or 0)
        input_ids[row, :len(ids)] = torch.as_tensor(ids, dtype=torch.long)
        attention_mask[row, :len(ids)] = 1

    result = {"input_ids": input_ids, "attention_mask": attention_mask}
    for key in ("entity_pos", "hts", "orig_labels", "rev_labels", "num_pairs", "pair_meta"):
        result[key] = [sample[key] for sample in batch]
    result["doc_ids"] = [sample["doc_id"] for sample in batch]
    result["titles"] = [sample["title"] for sample in batch]
    return result
