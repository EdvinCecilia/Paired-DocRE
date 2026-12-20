"""Prepare the fixed paired supervision pool and scoring artifacts."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
import mmap
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1337, 2027, 3407, 4517, 5627)
BUDGETS = ("0.01", "0.02", "0.05", "0.10", "0.20")
FOLDS = 5
PAID_DEV_SIZE = 29


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            json.dump(value, target, ensure_ascii=False, separators=(",", ":"))
            target.write("\n")
            target.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def text_sha256(sents):
    return hashlib.sha256(json.dumps(
        sents, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def iter_gzip_docs(path, chunk_size=1 << 20):
    """Incrementally decode one item at a time from a gzipped JSON array."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        buffer, pos = "", 0

        def next_token():
            nonlocal buffer, pos
            while True:
                if pos < len(buffer):
                    if buffer[pos] not in " \t\r\n":
                        return buffer[pos]
                    pos += 1
                else:
                    buffer, pos = source.read(chunk_size), 0
                    if not buffer:
                        return ""

        if next_token() != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        pos += 1
        if next_token() != "]":
            while True:
                if next_token() != "{":
                    raise ValueError(f"Expected a document in {path}")
                while True:
                    try:
                        doc, end = decoder.raw_decode(buffer, pos)
                    except json.JSONDecodeError:
                        chunk = source.read(chunk_size)
                        if not chunk:
                            raise
                        buffer, pos = buffer[pos:] + chunk, 0
                    else:
                        pos = end
                        break
                yield doc
                token = next_token()
                if token == "]":
                    break
                if token != ",":
                    raise ValueError(f"Expected a document separator in {path}")
                pos += 1
        pos += 1
        if next_token():
            raise ValueError(f"Unexpected trailing content in {path}")


# Framing tokens suffice to skip unselected JSON values without decoding them.
JSON_TOKEN = re.compile(
    rb'(?P<open>[{\[])|(?P<close>[}\]])|"(?:[^"\\]|\\.)*"|[,:]|[^\s{}\[\],:"]+'
)


def sealed_text_hashes(path):
    """Decode only each document's sentences, yielding hashes in file order."""
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        position = 0

        def take():
            nonlocal position
            match = JSON_TOKEN.search(raw, position)
            if match is None:
                raise ValueError("Unexpected end of sealed JSON")
            position = match.end()
            return match

        def expect(value):
            if take().group() != value:
                raise ValueError("Invalid sealed JSON structure")

        expect(b"[")
        token = take().group()
        while token != b"]":
            if token != b"{":
                raise ValueError("Expected a sealed document")
            text_hash = None
            while True:
                field = take().group()
                expect(b":")
                first = last = take()
                depth = int(first.lastgroup == "open")
                while depth:
                    last = take()
                    depth += (last.lastgroup == "open") - (last.lastgroup == "close")
                if field == b'"sents"':
                    text_hash = text_sha256(json.loads(raw[first.start():last.end()]))
                separator = take().group()
                if separator == b"}":
                    break
                if separator != b",":
                    raise ValueError("Invalid sealed document separator")
            if text_hash is None:
                raise ValueError("Sealed document is missing sentences")
            yield text_hash
            token = take().group()
            if token != b"]":
                if token != b",":
                    raise ValueError("Invalid sealed array separator")
                token = take().group()


def cluster_signatures(doc):
    signatures = []
    for cluster in doc["vertexSet"]:
        spans = set()
        for mention in cluster:
            sent, (start, end) = mention["sent_id"], mention["pos"]
            if not (0 <= sent < len(doc["sents"]) and 0 <= start < end <= len(doc["sents"][sent])):
                raise ValueError(f"Invalid mention span in {doc['title']}: {(sent, start, end)}")
            spans.add((sent, start, end))
        if not spans:
            raise ValueError(f"Empty cluster in {doc['title']}")
        signatures.append(tuple(sorted(spans)))
    return signatures


def alignment_diagnostics(original, revised, orig_keys, rev_keys):
    orig_counts, rev_counts = Counter(orig_keys), Counter(rev_keys)
    common = {key for key in orig_counts if orig_counts[key] == rev_counts[key] == 1}
    remaining = {
        (side, index): set(key)
        for side, keys in enumerate((orig_keys, rev_keys))
        for index, key in enumerate(keys) if key not in common
    }
    by_span = defaultdict(set)
    for node, spans in remaining.items():
        for span in spans:
            by_span[node[0], span].add(node)
    components = []
    while remaining:
        stack = [min(remaining)]
        sides = [{}, {}]
        while stack:
            node = stack.pop()
            spans = remaining.pop(node, None)
            if spans is None:
                continue
            side, index = node
            sides[side][index] = spans
            for span in spans:
                stack.extend(sorted(by_span[1 - side, span] & remaining.keys()))

        left, right = sides
        left_spans = set().union(*left.values())
        right_spans = set().union(*right.values())
        if any(len(spans) != len(set(map(frozenset, spans.values()))) for spans in sides):
            kind = "duplicate_cluster"
        elif left_spans == right_spans and len(left) == 1 < len(right) and (
            sum(map(len, right.values())) == len(right_spans)
        ):
            kind = "split"
        elif left_spans == right_spans and len(right) == 1 < len(left) and (
            sum(map(len, left.values())) == len(left_spans)
        ):
            kind = "merge"
        elif len(left) > 1 and len(right) > 1:
            kind = "restructured"
        else:
            kind = "span_change"
        components.append({
            "kind": kind,
            "orig_cluster_ids": sorted(left),
            "rev_cluster_ids": sorted(right),
            "orig_only_spans": sorted(left_spans - right_spans),
            "rev_only_spans": sorted(right_spans - left_spans),
            "affected_orig_relations": sum(
                label["h"] in left or label["t"] in left for label in original["labels"]
            ),
            "affected_rev_relations": sum(
                label["h"] in right or label["t"] in right for label in revised["labels"]
            ),
        })
    return {
        "signature_multiset_changed": orig_counts != rev_counts,
        "duplicate_orig_cluster_ids": [i for i, key in enumerate(orig_keys) if orig_counts[key] > 1],
        "duplicate_rev_cluster_ids": [i for i, key in enumerate(rev_keys) if rev_counts[key] > 1],
        "components": components,
    }


def strict_alignment(original, revised):
    """Return the original-to-revised entity permutation, or rejection details."""
    orig_keys, rev_keys = map(cluster_signatures, (original, revised))
    if (len(orig_keys) == len(set(orig_keys)) == len(rev_keys) == len(set(rev_keys))
            and set(orig_keys) == set(rev_keys)):
        rev_index = {key: index for index, key in enumerate(rev_keys)}
        return {index: rev_index[key] for index, key in enumerate(orig_keys)}, None
    return None, alignment_diagnostics(original, revised, orig_keys, rev_keys)


def labels_in_space(doc, rel2id, mapping=None):
    """Validate triples and consolidate repeated triples by unioning evidence."""
    triples = {}
    for label in doc["labels"]:
        h, t, pid = label["h"], label["t"], label["r"]
        if not (0 <= h < len(doc["vertexSet"]) and 0 <= t < len(doc["vertexSet"]) and h != t):
            raise ValueError(f"Invalid relation endpoints in {doc['title']}: {(h, t, pid)}")
        if pid not in rel2id or pid == "Na":
            raise ValueError(f"Invalid PID in {doc['title']}: {pid}")
        if mapping is not None:
            h, t = mapping[h], mapping[t]
        triples.setdefault((h, t, pid), set()).update(label["evidence"])
    return [
        {"h": h, "t": t, "r": pid, "evidence": sorted(evidence)}
        for (h, t, pid), evidence in triples.items()
    ]


def document_index(docs):
    result = {}
    for doc in docs:
        key = doc["title"], text_sha256(doc["sents"])
        if key in result:
            raise ValueError(f"Duplicate document key: {key}")
        result[key] = doc
    return result


def pair_training(original, revised, rel2id):
    orig_index, rev_index = map(document_index, (original, revised))
    if orig_index.keys() != rev_index.keys():
        raise ValueError("Original and revised train document keys differ")
    paired, rejected = [], []
    validation = Counter()
    for title, digest in sorted(orig_index):
        old, new = orig_index[title, digest], rev_index[title, digest]
        mapping, diagnostic = strict_alignment(old, new)
        orig_labels = labels_in_space(old, rel2id)
        inverse = None if mapping is None else {r: o for o, r in mapping.items()}
        rev_labels = labels_in_space(new, rel2id, inverse)
        validation["duplicate_orig_triples"] += len(old["labels"]) - len(orig_labels)
        validation["duplicate_rev_triples"] += len(new["labels"]) - len(rev_labels)
        if mapping is None:
            rejected.append({"title": title, "text_sha256": digest, **diagnostic})
            continue
        for orig_id, rev_id in mapping.items():
            orig_types = {mention["type"] for mention in old["vertexSet"][orig_id]}
            rev_types = {mention["type"] for mention in new["vertexSet"][rev_id]}
            validation["paired_cluster_type_conflicts"] += orig_types != rev_types
        paired.append({
            "doc_id": len(paired), "title": title, "text_sha256": digest,
            "sents": old["sents"], "vertexSet": old["vertexSet"],
            "orig_labels": orig_labels, "rev_labels": rev_labels,
        })
    hash_order = sorted(paired, key=lambda doc: (doc["text_sha256"], doc["doc_id"]))
    for index, doc in enumerate(hash_order):
        doc["fold"] = index % FOLDS
    return paired, rejected, dict(validation)


def align_dev(original, clean, rel2id):
    orig_index = document_index(original)
    aligned = []
    for doc in clean:
        digest = text_sha256(doc["sents"])
        old = orig_index.get((doc["title"], digest))
        if old is None:
            continue
        mapping, _ = strict_alignment(old, doc)
        if mapping is not None:
            aligned.append({
                "title": doc["title"], "text_sha256": digest,
                "sents": doc["sents"], "vertexSet": doc["vertexSet"],
                "orig_labels": labels_in_space(old, rel2id, mapping),
                "rev_labels": labels_in_space(doc, rel2id),
            })
    return aligned


def build_audit_manifests(paired):
    doc_ids = sorted(doc["doc_id"] for doc in paired)
    paid_dev = sorted(random.Random(f"paid_dev:{SEEDS[0]}").sample(doc_ids, PAID_DEV_SIZE))
    manifests = {}
    for protocol in ("zero_extra_dev", "audit_split_dev"):
        held_out = paid_dev if protocol == "audit_split_dev" else []
        pool = set(doc_ids) - set(held_out)
        folds = [
            sorted(doc["doc_id"] for doc in paired if doc["fold"] == fold and doc["doc_id"] in pool)
            for fold in range(FOLDS)
        ]
        runs = {}
        for seed in SEEDS:
            rng = random.Random(seed)
            permutations = [rng.sample(fold, len(fold)) for fold in folds]
            budgets = {}
            for budget in BUDGETS:
                n_total = int(len(paired) * Decimal(budget))
                available = not held_out or Decimal(budget) >= Decimal("0.05")
                n_train = n_total - len(held_out) if available else 0
                quotient, remainder = divmod(n_train, FOLDS)
                entries = []
                for fold, ids in enumerate(permutations):
                    n_k = quotient + (fold < remainder)
                    if n_k > len(ids):
                        raise ValueError("Audit quota exceeds fold population")
                    entries.append({
                        "fold": fold, "N_k": len(ids), "n_k": n_k,
                        "pi_d": n_k / len(ids) if ids else 0.0, "doc_ids": ids[:n_k],
                    })
                budgets[budget] = {
                    "available": available, "n_total": n_total, "n_train": n_train,
                    "doc_ids": sorted(doc_id for fold in entries for doc_id in fold["doc_ids"]),
                    "folds": entries,
                }
            runs[str(seed)] = budgets
        manifests[protocol] = {
            "paid_dev_ids": held_out, "train_pool_ids": sorted(pool), "seeds": runs,
        }
    return manifests


def train_facts(docs, label_key="labels"):
    facts = set()
    for doc in docs:
        names = [{mention["name"] for mention in cluster} for cluster in doc["vertexSet"]]
        for label in doc[label_key]:
            facts.update((head, tail, label["r"])
                         for head in names[label["h"]] for tail in names[label["t"]])
    return facts


def prepare(raw, output):
    sources = {
        "orig_train": "docred/train_annotated.json", "orig_dev": "docred/dev.json",
        "distant": "docred/train_distant.json.gz", "rev_train": "redocred/train_revised.json",
        "rev_dev": "redocred/dev_revised.json", "sealed_test": "redocred/test_revised.json",
        "relations": "meta/rel_info.json",
    }
    paths = {key: raw / name for key, name in sources.items()}
    pids = sorted(read_json(paths["relations"]))
    if len(pids) != 96 or any(re.fullmatch(r"P[1-9][0-9]*", pid) is None for pid in pids):
        raise ValueError("Expected 96 Wikidata relation IDs")
    rel2id = {"Na": 0, **{pid: index for index, pid in enumerate(pids, 1)}}
    orig_train, orig_dev, rev_train, rev_dev = (
        read_json(paths[key]) for key in ("orig_train", "orig_dev", "rev_train", "rev_dev")
    )
    paired, rejected, validation = pair_training(orig_train, rev_train, rel2id)
    train_hashes = {text_sha256(doc["sents"]) for doc in rev_train}
    dev_hashes = {text_sha256(doc["sents"]) for doc in rev_dev}
    test_hash_list = list(sealed_text_hashes(paths["sealed_test"]))
    test_hashes = set(test_hash_list)
    orig_dev_hashes = {text_sha256(doc["sents"]) for doc in orig_dev}
    dev_clean, dev_removed = [], []
    for doc in rev_dev:
        digest = text_sha256(doc["sents"])
        if digest in train_hashes:
            dev_removed.append({"title": doc["title"], "text_sha256": digest})
        else:
            dev_clean.append(doc)
    overlaps = {
        "train_dev": len(train_hashes & dev_hashes),
        "train_test": len(train_hashes & test_hashes),
        "dev_test": len(dev_hashes & test_hashes),
        "orig_dev_rev_dev": len(orig_dev_hashes & dev_hashes),
        "orig_dev_rev_test": len(orig_dev_hashes & test_hashes),
    }
    observed = (len(orig_train), len(paired), len(rejected), len(dev_clean),
                len(dev_removed), len(test_hash_list), overlaps["train_test"], overlaps["dev_test"])
    if observed != (3053, 2924, 129, 499, 1, 500, 0, 0):
        raise ValueError(f"Unexpected corpus sizes or exact overlaps: {observed}")
    raw_files = {*sources.values()}
    raw_files.update(name for name in ("docred/train_annotated.json.gz", "docred/dev.json.gz")
                     if (raw / name).is_file())
    raw_hashes = {name: file_sha256(raw / name) for name in sorted(raw_files)}
    dev_aligned = align_dev(orig_dev, dev_clean, rel2id)
    artifacts = {
        "rel2id.json": rel2id,
        "paired_train.json": paired,
        "unmatched_train_audit.json": {
            "matched": len(paired), "unmatched": len(rejected),
            "reason_counts": dict(sorted(Counter(
                reason for doc in rejected
                for reason in {component["kind"] for component in doc["components"]}
            ).items())),
            "documents": rejected,
        },
        "dev_clean.json": dev_clean,
        "dev_orig_aligned.json": dev_aligned,
        "test_sealed_meta.json": {
            "sha256": raw_hashes[sources["sealed_test"]], "doc_count": len(test_hash_list),
        },
        "audit_manifests.json": build_audit_manifests(paired),
        "train_facts_orig.json": sorted(train_facts(paired, "orig_labels")),
    }
    distant_file = "train_facts_distant.json"
    artifacts[distant_file] = sorted(train_facts(iter_gzip_docs(paths["distant"])))
    output.mkdir(parents=True, exist_ok=True)
    for filename, artifact in artifacts.items():
        write_json(output / filename, artifact)
    frequencies = Counter(label["r"] for doc in paired for label in doc["orig_labels"])
    manifest = {
        "raw_sha256": raw_hashes,
        "processed_sha256": {
            name: file_sha256(output / name) for name in sorted(artifacts)
        },
        "exact_text_overlaps": overlaps,
        "dev_removed": dev_removed,
        "dev_orig_aligned_count": len(dev_aligned),
        "train_validation": validation,
        "train_relation_freqs": {pid: frequencies[pid] for pid in pids},
    }
    write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    prepare(args.raw_dir, args.output_dir)
