"""Training, out-of-fold caching, and scoring for the paired DocRED protocol."""

import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import Counter
from copy import copy
from itertools import accumulate, combinations, islice
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup

from src.baselines.atgl import atgl_loss, dr_atgl_components
from src.data import DocREDataset, collate_docre, load_rel2id
from src.imputer import ContextualOOFImputer
from src.losses import (
    at_loss,
    decode_atlop,
    dr_step_loss,
    neg_downweight_at_loss,
    pa_fn_margin_loss,
    paired_forward_bce_loss,
    soft_at_loss,
    soft_bce_loss,
    ssr_pu_loss,
)
from src.metrics import evaluate_comprehensive, paired_bootstrap
from src.model import ATLOPModel

DR_VARIANTS = {"dr_atloss", "dr_atloss_unbounded", "dr_atloss_lambda1"}
SOFT_PAIRED_VARIANTS = {"soft_atloss_paired", "soft_atgl_paired", "soft_bce_paired"}
PAIRED_VARIANTS = SOFT_PAIRED_VARIANTS | {"nndr_atloss", "nndr_atgl"}
ATGL_VARIANTS = {"finetune_atgl", "atlop_oracle_atgl", "soft_atgl_paired", "nndr_atgl"}
ORACLE_VARIANTS = {"atlop_oracle", "atlop_oracle_atgl"}
FINETUNE_VARIANTS = {"finetune", "finetune_atgl"}
IMPUTED = DR_VARIANTS | PAIRED_VARIANTS | {"soft_atloss"}
VARIANTS = (
    "atlop_orig", "atlop_oracle", "atlop_oracle_atgl", "atlop_replace", "direct_mix",
    "oversample_downweight", "finetune", "finetune_atgl", "soft_atloss", "dr_atloss",
    "dr_atloss_unbounded", "dr_atloss_lambda1", "pa_fn", "ssr_pu",
    "paired_forward", "nndr_atloss", "soft_atloss_paired", "nndr_atgl", "soft_atgl_paired",
    "soft_bce_paired",
)
DEV_TRACKS = ("zero_extra_dev", "audit_split_dev", "public_dev")
EVAL_SPLITS = ("audit_split_dev", "public_dev", "test_sealed", "dev_clean_499")


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_write(path, write, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", encoding=None if binary else "utf-8",
        dir=path.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, data):
    atomic_write(path, lambda stream: json.dump(data, stream, indent=2, allow_nan=False))


def save_npz(path, **arrays):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays), binary=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def audit_manifest(args, budget=None):
    track = "audit_split_dev" if args.dev_track == "audit_split_dev" else "zero_extra_dev"
    manifest = read_json(args.data_dir / "audit_manifests.json")[track]
    if budget is None:
        return manifest
    for key, entry in manifest["seeds"][str(args.audit_seed)].items():
        if float(key) == budget:
            if not entry["available"]:
                raise ValueError(f"Budget {budget:g} is unavailable under {track}")
            return entry
    raise ValueError(f"No audit manifest for {track}, seed {args.audit_seed}, budget {budget:g}")


def paid_dev_ids(args):
    return set(audit_manifest(args)["paid_dev_ids"])


def training_pool(args, variant):
    docs = read_json(args.data_dir / "paired_train.json")
    held_out = paid_dev_ids(args) if args.dev_track == "audit_split_dev" else set()
    docs = [doc for doc in docs if doc["doc_id"] not in held_out]
    probs = {}
    if variant in ORACLE_VARIANTS:
        probs = {doc["doc_id"]: 1.0 for doc in docs}
    elif variant != "atlop_orig":
        entry = audit_manifest(args, args.budget)
        probs = {doc_id: fold["pi_d"] for fold in entry["folds"] for doc_id in fold["doc_ids"]}
        pool = {doc["doc_id"] for doc in docs}
        if not probs or set(probs) != set(entry["doc_ids"]) or not set(probs) <= pool:
            raise ValueError("Audit selection must be nonempty and contained in the training pool")
        if not all(0 < pi <= 1 for pi in probs.values()):
            raise ValueError("Audit inclusion probabilities must be in (0, 1]")
    visible = [
        {key: value for key, value in doc.items()
         if key != "rev_labels" or doc["doc_id"] in probs}
        for doc in docs
    ]
    return visible, probs


def evaluation_data(args, split):
    if split == "audit_split_dev":
        if args.dev_track != "audit_split_dev":
            raise ValueError("Paid dev requires --dev-track audit_split_dev")
        ids = paid_dev_ids(args)
        paired = [
            doc for doc in read_json(args.data_dir / "paired_train.json")
            if doc["doc_id"] in ids
        ]
        return [dict(doc, labels=doc["rev_labels"]) for doc in paired], paired
    if split in {"public_dev", "dev_clean_499"}:
        if split == "public_dev" and args.dev_track != "public_dev":
            raise ValueError("Public dev requires --dev-track public_dev")
        return (
            read_json(args.data_dir / "dev_clean.json"),
            read_json(args.data_dir / "dev_orig_aligned.json"),
        )
    if split == "test_sealed" and getattr(args, "eval_split", None) == "test_sealed":
        from scripts.prepare import align_dev

        path = args.raw_dir / "redocred" / "test_revised.json"
        sealed = read_json(args.data_dir / "test_sealed_meta.json")
        if file_digest(path) != sealed["sha256"]:
            raise ValueError("Sealed test file does not match the prepared corpus hash")
        gold = read_json(path)
        if len(gold) != sealed["doc_count"]:
            raise ValueError("Sealed test document count differs from the manifest")
        original = read_json(args.raw_dir / "docred" / "dev.json")
        return gold, align_dev(original, gold, load_rel2id(args.data_dir / "rel2id.json"))
    raise ValueError(f"Evaluation split {split!r} was not authorized")


def dataset(docs, tokenizer, rel2id, args, mode):
    return DocREDataset(docs, tokenizer, rel2id, label_mode=mode,
                        max_seq_length=args.max_seq_length)


def new_model(args, rel2id):
    return ATLOPModel(
        args.model_name_or_path, num_labels=len(rel2id),
        grad_checkpointing=args.grad_checkpointing,
    ).to(torch.device(args.device))


def forward(model, batch, args, *, bf16, pair_emb=False):
    device = torch.device(args.device)
    amp = bf16 and args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        result = model(
            batch["input_ids"].to(device), batch["attention_mask"].to(device),
            batch["entity_pos"], batch["hts"], return_pair_emb=pair_emb,
        )
    if result["pair_counts"] != batch["num_pairs"]:
        raise ValueError("Model output does not match the frozen candidate space")
    return result


def microbatch(data, index):
    return collate_docre([data[index]])


def predict(model, gold, tokenizer, rel2id, args, *, top_margins=None):
    model.eval()
    data = dataset(gold, tokenizer, rel2id, args, "rev")
    id_to_rel = {index: pid for pid, index in rel2id.items()}
    predictions, probabilities = [], []
    with torch.inference_mode():
        for index in range(len(data)):
            batch = microbatch(data, index)
            scores = forward(model, batch, args, bf16=False)["logits"].float()
            pairs = batch["hts"][0]
            title = batch["titles"][0]
            margins = scores[:, 1:] - scores[:, :1]
            if top_margins is not None:
                top_margins.extend(margins.amax(dim=-1).cpu().tolist())
            probs = margins.sigmoid().cpu().numpy()
            matrix = decode_atlop(scores, num_labels=len(rel2id),
                                  max_pred_per_pair=args.max_pred_per_pair)
            for row, rel in matrix[:, 1:].nonzero().cpu().tolist():
                h, t = pairs[row]
                predictions.append({
                    "title": title, "h_idx": h, "t_idx": t, "r": id_to_rel[rel + 1],
                    "score": float(probs[row, rel]),
                })
            probabilities.append(probs)
    return predictions, probabilities


def score_predictions(model, gold, aligned, tokenizer, rel2id, args):
    top_margins = [] if args.variant in PAIRED_VARIANTS else None
    preds, probs = predict(model, gold, tokenizer, rel2id, args, top_margins=top_margins)
    metrics = evaluate_comprehensive(
        preds, gold, aligned,
        read_json(args.data_dir / "train_facts_orig.json"),
        read_json(args.data_dir / "train_facts_distant.json"), probs=probs,
        rel2id=rel2id, train_relation_freqs=read_json(
            args.data_dir / "manifest.json",
        ).get("train_relation_freqs"),
    )
    if top_margins:
        quantiles = np.quantile(top_margins, [0.05, 0.25, 0.5, 0.75, 0.95])
        metrics["top_margin_quantiles"] = dict(zip(("p05", "p25", "p50", "p75", "p95"),
                                                   quantiles.tolist()))
    return preds, metrics


def paired_statistics(data, props, variant, relation_count):
    """Estimate clean PU prevalences or original-label noise from visible audits."""
    cells = np.zeros((2, 2, relation_count), dtype=np.float64)
    for index, doc in enumerate(data.docs):
        if doc["doc_id"] not in props:
            continue
        sample = data[index]
        orig = sample["orig_labels"][:, 1:].bool()
        revised = sample["rev_labels"][:, 1:].bool()
        weight = 1.0 / props[doc["doc_id"]]
        for observed in (0, 1):
            for clean in (0, 1):
                cells[observed, clean] += (
                    (orig == observed) & (revised == clean)
                ).sum(0).numpy() * weight

    def shrink(numerator, denominator):
        pooled = (numerator.sum() + 0.5) / (denominator.sum() + 1)
        # Express smoothing in audited-pair units rather than HT-expanded units.
        strength = 20 * np.mean([1 / pi for pi in props.values()])
        return (numerator + strength * pooled) / (denominator + strength)

    if variant == "ssr_pu":
        return (shrink(cells[:, 1].sum(axis=0), cells.sum(axis=(0, 1))),)
    sensitivity = shrink(cells[1, 1], cells[:, 1].sum(axis=0))
    false_positive = shrink(cells[1, 0], cells[:, 0].sum(axis=0))
    return sensitivity, false_positive


def visible_data_metadata(args, docs, props, rel2id):
    return {
        "dev_track": args.dev_track, "budget": args.budget, "audit_seed": args.audit_seed,
        "visible_data_sha256": digest(docs), "pi_audit": {str(k): v for k, v in props.items()},
        "rel2id": rel2id,
    }


def imputer_metadata(args, docs, props, rel2id, teacher_cache):
    return {
        **visible_data_metadata(args, docs, props, rel2id),
        "teacher_metadata_sha256": file_digest(teacher_cache / "manifest.json"),
        "margin_core": args.margin_core, "margin_tail": args.margin_tail,
    }


def teacher_cache_path(args):
    path = args.runs_dir / "oof_teachers" / f"{args.model_tag}_s{args.seed}"
    if args.dev_track != "zero_extra_dev":
        return path / args.dev_track
    return path


def imputer_cache_path(args, kind="imputer"):
    return (args.runs_dir / kind / f"{args.model_tag}_s{args.seed}"
            / f"{args.dev_track}_b{args.budget:g}_a{args.audit_seed}")


def shuffled_passes(indices, rng):
    order = list(indices)
    while order:
        rng.shuffle(order)
        yield from order


def paired_step(doc_loss, parameters, audited, unaudited, audit_rate, *,
                lambda_g, beta, subtract_audit, device):
    """Backpropagate one paired objective and return its detached step diagnostics."""
    hard_risk = torch.zeros((), device=device)
    control_u = torch.zeros_like(hard_risk)
    control_a = torch.zeros_like(hard_risk)
    ctrl_grad = [None] * len(parameters)

    def accumulate_control(term):
        if not term.requires_grad or lambda_g == 0:
            return
        grads = torch.autograd.grad(term, parameters, allow_unused=True)
        for i, grad in enumerate(grads):
            if grad is not None:
                if ctrl_grad[i] is None:
                    ctrl_grad[i] = grad.clone()
                else:
                    ctrl_grad[i].add_(grad)

    for index in unaudited:
        term = ((1.0 - audit_rate) / len(unaudited)) * doc_loss(index, "full")
        control_u += term.detach()
        if not subtract_audit:
            if term.requires_grad and lambda_g != 0:
                (lambda_g * term).backward()
        else:
            accumulate_control(term)
        del term

    audit_weight = audit_rate / len(audited)
    for index, pi in audited:
        hard, control = doc_loss(index, "audit")
        hard = (audit_weight / pi) * hard
        hard_risk += hard.detach()
        control_weight = audit_weight * (1.0 / pi - 1.0)
        keep_control_graph = subtract_audit and lambda_g != 0 and control_weight != 0
        if hard.requires_grad:
            hard.backward(retain_graph=keep_control_graph)
        control_a += control_weight * control.detach()
        if keep_control_graph:
            accumulate_control(-control_weight * control)
        del hard, control

    delta = control_u - control_a
    use_control = not subtract_audit or delta.item() > -beta
    if use_control:
        for parameter, grad in zip(parameters, ctrl_grad):
            if grad is not None:
                if parameter.grad is None:
                    parameter.grad = grad.mul_(lambda_g)
                else:
                    parameter.grad.add_(grad, alpha=lambda_g)
    applied_control = delta.clamp_min(-beta) if subtract_audit else control_u
    loss = hard_risk + lambda_g * applied_control
    return loss, torch.stack((hard_risk, control_u, control_a, delta)), not use_control


def original_pool(docs):
    return [{key: doc[key] for key in doc if key != "rev_labels"} for doc in docs]


def load_original_checkpoint(path, pool_hash, rel2id, *, require_no_revisions=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config.get("variant") != "atlop_orig":
        raise ValueError("Expected an atlop_orig initialization checkpoint")
    if require_no_revisions and config.get("revised_train_docs") != 0:
        raise ValueError("Initialization checkpoint must document zero revised training docs")
    if config.get("original_pool_sha256") != pool_hash:
        raise ValueError("Initialization checkpoint used a different original-label pool")
    if config.get("rel2id") != rel2id:
        raise ValueError("Initialization checkpoint uses a different relation mapping")
    return checkpoint["model"], file_digest(path)


def fit_model(args, docs, props, tokenizer, rel2id, *, output_dir,
              imputer_dir=None, validation=None, initialization=None, paired_recovery=None,
              finetune_order=None):
    seed_everything(args.seed)
    device = torch.device(args.device)
    t_start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = new_model(args, rel2id)
    variant = args.variant
    output_dir.mkdir(parents=True, exist_ok=True)
    pool_hash = digest(original_pool(docs))
    init_hash = None
    if initialization is not None:
        state, init_hash = initialization
        model.load_state_dict(state)
    elif args.init_checkpoint:
        state, init_hash = load_original_checkpoint(args.init_checkpoint, pool_hash, rel2id)
        model.load_state_dict(state)
        del state

    audit = [i for i, doc in enumerate(docs) if doc["doc_id"] in props]
    is_dr = variant in DR_VARIANTS
    is_paired = variant in PAIRED_VARIANTS
    mode = "orig" if variant == "atlop_orig" else "paired"
    data = dataset(docs, tokenizer, rel2id, args, mode)
    audit_set = set(audit)
    if variant in FINETUNE_VARIANTS:
        indices = audit
    else:
        indices = list(range(len(docs)))
    pairs = [len(doc["vertexSet"]) * (len(doc["vertexSet"]) - 1) for doc in docs]
    mean_pairs = sum(pairs) / len(pairs)
    if mean_pairs == 0:
        raise ValueError("The training pool contains no candidate pairs")

    relation_count = len(rel2id) - 1
    control_scale = 1.0 if variant == "dr_atloss_lambda1" else getattr(args, "lambda_g", 0.25)
    params = ()
    if variant in {"ssr_pu", "paired_forward"}:
        params = tuple(torch.as_tensor(x, dtype=torch.float32, device=device)
                       for x in paired_statistics(data, props, variant, relation_count))

    def imputed_probs(index, logits):
        doc = docs[index]
        with np.load(imputer_dir / "docs" / f"{doc['doc_id']}.npz", allow_pickle=False) as cache:
            m = torch.from_numpy(cache["m_d"]).to(device=device, dtype=torch.float32)
        if m.shape != logits[:, 1:].shape:
            raise ValueError(f"Imputation candidate mismatch for document {doc['doc_id']}")
        return m

    use_bounded = (getattr(args, "bounded_margin", variant != "soft_bce_paired")
                   and variant != "dr_atloss_unbounded")

    def pair_loss(logits, probs):
        if variant == "soft_bce_paired":
            return soft_bce_loss(
                logits, probs, pos_weight=getattr(args, "bce_pos_weight", 1.0),
                bounded_margin=use_bounded, margin_B=args.margin_core, margin_D=args.margin_tail,
            )
        if variant in ATGL_VARIANTS:
            return dr_atgl_components(
                logits, probs, alpha=args.atgl_alpha, core=args.margin_core, tail=args.margin_tail,
                use_bounded=use_bounded,
            ).sum(-1).mean()
        return soft_at_loss(
            logits, probs, core=args.margin_core, tail=args.margin_tail,
            use_bounded=use_bounded,
        ).mean()

    def doc_loss(index, stream):
        batch = microbatch(data, index)
        logits = forward(model, batch, args, bf16=True)["logits"].float()
        if not pairs[index]:
            zero = logits.sum()
            return (zero, zero) if stream == "audit" else zero
        if variant in IMPUTED:
            w = pairs[index] / mean_pairs
            control_logits = logits
            if stream == "audit" and variant in SOFT_PAIRED_VARIANTS:
                control_logits = logits.detach()
            control = w * pair_loss(control_logits, imputed_probs(index, logits))
            if not is_paired:
                control = control_scale * control
            if stream == "audit":
                hard = pair_loss(logits, batch["rev_labels"][0][:, 1:].to(device))
                return w * hard, control
            return control
        audited = index in audit_set
        if audited and variant == "pa_fn":
            return pa_fn_margin_loss(
                logits, batch["orig_labels"][0].to(device), batch["rev_labels"][0].to(device),
            ).mean()
        labels = batch["rev_labels" if audited else "orig_labels"][0].to(device)
        if variant in ATGL_VARIANTS:
            return atgl_loss(logits, labels, alpha=args.atgl_alpha)
        if variant == "paired_forward":
            if audited:
                return torch.nn.functional.binary_cross_entropy_with_logits(
                    logits[:, 1:] - logits[:, :1], labels[:, 1:],
                )
            return paired_forward_bce_loss(logits, labels, *params).mean()
        if audited and variant == "ssr_pu":
            margins = logits[:, 1:] - logits[:, :1]
            return torch.nn.functional.binary_cross_entropy_with_logits(margins, labels[:, 1:])
        if variant == "ssr_pu":
            return ssr_pu_loss(logits, labels, *params).mean()
        if not audited and variant == "oversample_downweight":
            return neg_downweight_at_loss(logits, labels, neg_weight=args.neg_weight).mean()
        return at_loss(logits, labels)

    encoder_lr = args.encoder_lr
    if encoder_lr is None:
        arch = AutoConfig.from_pretrained(args.model_name_or_path).model_type
        encoder_lr = 3e-5 if arch == "roberta" else 5e-5
    encoder_ids = {id(param) for param in model.encoder.parameters()}
    optim_groups = []
    for is_encoder, lr in ((True, encoder_lr), (False, args.head_lr)):
        for decay in (False, True):
            params_group = [
                p for p in model.parameters() if p.requires_grad
                and (id(p) in encoder_ids) == is_encoder and (p.ndim > 1) == decay
            ]
            if params_group:
                optim_groups.append({
                    "params": params_group, "lr": lr,
                    "weight_decay": args.weight_decay if decay else 0.0,
                })
    optimizer = torch.optim.AdamW(optim_groups)
    updates_per_epoch = math.ceil(len(docs) / args.grad_accum)
    total_updates = args.max_updates or args.epochs * updates_per_epoch
    if finetune_order is not None:
        if variant != "finetune" or len(finetune_order) != total_updates * args.grad_accum:
            raise ValueError("Expected one audited document per teacher microbatch")
        if not set(finetune_order) <= audit_set:
            raise ValueError("Teacher replay includes unaudited documents")
    warmup = math.floor(args.warmup_ratio * total_updates)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    if args.save_update and not 0 < args.save_update <= total_updates:
        raise ValueError("--save-update must identify an update within the training schedule")
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "handler"}
    if finetune_order is not None:
        config["replay_sha256"] = digest([docs[i]["doc_id"] for i in finetune_order])
    if variant == "soft_bce_paired":
        config["bce_pos_weight"] = getattr(args, "bce_pos_weight", 1.0)
    else:
        config.pop("bce_pos_weight", None)
    config.update(
        train_docs=len(docs), revised_train_docs=len(audit),
        audited_train_docs=len(audit), audited_ids=[docs[i]["doc_id"] for i in audit],
        pi_audit=props, rel2id=rel2id,
        max_updates=total_updates, encoder_lr=encoder_lr, warmup_updates=warmup,
        audit_rate=len(audit) / len(docs),
        residual_weight_ess=(sum(1 / pi for pi in props.values()) ** 2
                             / sum(1 / pi**2 for pi in props.values())) if props else None,
        init_checkpoint_sha256=init_hash,
        paired_statistics=[parameter.tolist() for parameter in params],
        original_pool_sha256=pool_hash,
        imputer_manifest_sha256=file_digest(imputer_dir / "manifest.json") if imputer_dir else None,
    )
    # The final metrics file is the completion marker, including deferred runs.
    (output_dir / "metrics.json").unlink(missing_ok=True)
    save_json(output_dir / "config.json", config)

    def save_checkpoint(filename, update):
        atomic_write(output_dir / filename, lambda stream: torch.save(
            {"model": model.state_dict(), "config": config, "update": update}, stream,
        ), binary=True)

    rng = random.Random(args.seed)
    audit_rng = random.Random(f"audit:{args.seed}")
    if is_paired:
        unaudited_stream = shuffled_passes((i for i in indices if i not in audit_set), rng)
        audit_samples = [(i, props[docs[i]["doc_id"]]) for i in audit]
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
    oversample = variant in {"direct_mix", "oversample_downweight"}
    cumulative_weights = list(accumulate(
        args.audit_oversample if i in audit_set else 1.0 for i in indices
    )) if oversample else None
    history = []
    best_score = -math.inf
    best_epoch = None
    evaluation = None
    update = 0
    audit_rate = len(audit) / len(docs)
    resume_batches = None
    if paired_recovery is not None:
        if (not is_paired and finetune_order is None) or validation is not None or not args.select_last:
            raise ValueError("Recovery requires paired training or teacher replay with deferred evaluation")
        update, history, resume_batches = paired_recovery.restore(
            config, model, optimizer, scheduler, device, updates_per_epoch)
        # Recreate both private sampling streams from their seeds without any model calls.
        if is_paired:
            for _ in range(update * args.grad_accum):
                audit_rng.choice(audit_samples)
                next(unaudited_stream)
        t_start -= paired_recovery.elapsed
    while update < total_updates:
        model.train()
        epoch_start = update
        batch_losses, grad_norms = [], []
        paired_diagnostics, clamp_count = [], 0
        if resume_batches is not None:
            batch_losses, grad_norms, paired_diagnostics, clamp_count = resume_batches
            epoch_start -= len(grad_norms)
            resume_batches = None
        while update < min(epoch_start + updates_per_epoch, total_updates):
            optimizer.zero_grad(set_to_none=True)
            if is_paired:
                loss, diagnostics, clamped = paired_step(
                    doc_loss, parameters,
                    [audit_rng.choice(audit_samples) for _ in range(args.grad_accum)],
                    list(islice(unaudited_stream, args.grad_accum)), audit_rate,
                    lambda_g=args.lambda_g, beta=args.ctrl_beta,
                    subtract_audit=variant not in SOFT_PAIRED_VARIANTS, device=device,
                )
                batch_losses.append(loss)
                paired_diagnostics.append(diagnostics)
                clamp_count += clamped
            else:
                for micro in range(args.grad_accum):
                    if finetune_order is not None:
                        idx = finetune_order[update * args.grad_accum + micro]
                    elif oversample:
                        idx = rng.choices(indices, cum_weights=cumulative_weights, k=1)[0]
                    else:
                        idx = rng.choice(indices)
                    if is_dr:
                        # Backpropagate the full-pool term first so only one graph is
                        # live when the A forward computes both residual terms.
                        control_full = doc_loss(idx, "full")
                        (control_full / args.grad_accum).backward()
                        audit_index = audit_rng.choice(audit)
                        hard, control = doc_loss(audit_index, "audit")
                        pi = hard.new_tensor(props[docs[audit_index]["doc_id"]])
                        residual = dr_step_loss(hard.new_zeros(1), hard, control, pi, audit_rate)
                        (residual / args.grad_accum).backward()
                        loss = control_full.detach() + residual.detach()
                    else:
                        loss = doc_loss(idx, "full")
                        (loss / args.grad_accum).backward()
                    batch_losses.append(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True,
            )
            grad_norms.append(norm.detach())
            optimizer.step()
            scheduler.step()
            update += 1
            if paired_recovery is not None and update % updates_per_epoch and update < total_updates:
                paired_recovery.save(
                    update, config, model, optimizer, scheduler, history,
                    (batch_losses, grad_norms, paired_diagnostics, clamp_count),
                    time.monotonic() - t_start, device)
            if update == args.save_update:
                save_checkpoint("warm_start.pt", update)
        record = {
            "epoch": len(history) + 1, "updates": update,
            "train_loss": torch.stack(batch_losses).mean().item(),
            "mean_grad_norm": torch.stack(grad_norms).mean().item(),
            "max_grad_norm": torch.stack(grad_norms).max().item(),
        }
        if is_paired:
            means = torch.stack(paired_diagnostics).mean(dim=0).tolist()
            record.update(zip(("mean_r_a", "mean_ctrl_u", "mean_ctrl_a", "mean_delta"), means))
            record["clamp_rate"] = clamp_count / len(paired_diagnostics)
            record["p95_grad_norm"] = torch.stack(grad_norms).quantile(0.95).item()
        if validation is not None and (not args.select_last or update == total_updates):
            preds, metrics = score_predictions(model, *validation, tokenizer, rel2id, args)
            record["dev"] = metrics
            if args.select_last or metrics["f1"] > best_score:
                best_score = metrics["f1"]
                best_epoch = record["epoch"]
                evaluation = (preds, metrics)
                save_checkpoint("best.pt", update)
        history.append(record)
        save_json(output_dir / "history.json", history)
    if evaluation is None:
        best_epoch = len(history)
        save_checkpoint("best.pt", update)
    metrics = {
        "best_epoch": best_epoch, "updates": update, "eval_split": None,
        "elapsed_seconds": time.monotonic() - t_start,
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }
    preds = []
    if evaluation is not None:
        preds, scores = evaluation
        metrics.update(scores, eval_split=args.dev_track, gold_sha256=digest(validation[0]))
    save_json(output_dir / "dev_predictions.json", preds)
    save_json(output_dir / "metrics.json", metrics)
    return model


def train(args):
    if args.variant in FINETUNE_VARIANTS and args.init_checkpoint is None:
        raise ValueError(f"{args.variant} requires --init-checkpoint")
    if args.variant == "atlop_orig" and args.init_checkpoint is not None:
        raise ValueError("atlop_orig starts from the pretrained backbone")
    if args.variant in ({"atlop_orig"} | ORACLE_VARIANTS):
        args.budget = float(args.variant in ORACLE_VARIANTS)
    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    docs, props = training_pool(args, args.variant)
    validation = None
    if args.dev_track != "zero_extra_dev" and not args.defer_eval:
        validation = evaluation_data(args, args.dev_track)
    imputer_dir = None
    if args.variant in IMPUTED:
        override = getattr(args, "imputer_dir", None)
        imputer_dir = override if override is not None else imputer_cache_path(args)
        metadata = read_json(imputer_dir / "manifest.json")
        if override is not None:
            expected = visible_data_metadata(args, docs, props, rel2id)
            matches = all(metadata.get(key) == value for key, value in expected.items())
        else:
            expected = imputer_metadata(args, docs, props, rel2id, teacher_cache_path(args))
            matches = metadata == expected
        if not matches:
            raise ValueError("Imputer cache does not match the visible training data and audit")
    fit_model(args, docs, props, tokenizer, rel2id, output_dir=args.output_dir,
              imputer_dir=imputer_dir, validation=validation)


def audit_teacher_diagnostics(cache, audited_data):
    scores, labels, unobserved = [], [], []
    for sample in audited_data:
        with np.load(cache / "docs" / f"{sample['doc_id']}.npz", allow_pickle=False) as arrays:
            scores.append(arrays["m_d"].ravel())
        labels.append(sample["rev_labels"][:, 1:].bool().numpy().ravel())
        unobserved.append(~sample["orig_labels"][:, 1:].bool().numpy().ravel())
    scores, labels, unobserved = map(np.concatenate, (scores, labels, unobserved))

    def auprc(y, p):
        return float(average_precision_score(y, p)) if y.any() else None

    def mean(values):
        return float(values.mean(dtype=np.float64)) if values.size else None

    p0, y0 = scores[unobserved], labels[unobserved]
    positive = p0[y0]
    return {
        "oof_auprc": auprc(labels, scores),
        "oof_brier": mean(np.square(scores - labels)),
        "s0_auprc": auprc(y0, p0),
        "s0_brier": mean(np.square(p0 - y0)),
        "s0_ratio": float(p0.sum(dtype=np.float64) / positive.size) if positive.size else None,
        "s0_mean_pos": mean(positive),
        "s0_mean_neg": mean(p0[~y0]),
        "s0_frac_pos_gt_05": mean(positive > 0.5),
    }


def train_audit_teachers(args):
    """Fit each teacher on source-fold audits and score its held-out documents."""
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be finite and > 0")
    docs, props = training_pool(args, "finetune")
    original = original_pool(docs)
    folds = range(5)
    if {doc["fold"] for doc in original} != set(folds):
        raise ValueError("Expected five nonempty outer folds")
    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    pool_hash = digest(original)
    initialization = load_original_checkpoint(
        args.init_checkpoint, pool_hash, rel2id, require_no_revisions=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    cache = args.output_dir or imputer_cache_path(args, "audit_imputer")
    settings = {key: getattr(args, key) for key in (
        "seed", "model_name_or_path", "max_seq_length", "max_updates", "grad_accum",
        "encoder_lr", "head_lr", "weight_decay", "warmup_ratio", "grad_clip",
        "device", "bf16", "grad_checkpointing", "temperature",
    )}
    settings.update(original_pool_sha256=pool_hash, init_checkpoint_sha256=initialization[1],
                    rel2id=rel2id)
    teacher_args = copy(args)
    teacher_args.variant = "finetune"
    teacher_args.save_update = None
    audited = [doc for doc in docs if doc["doc_id"] in props]
    completion = cache / "manifest.json"
    completion.unlink(missing_ok=True)
    fold_rates = {}
    for fold in folds:
        # Only the source records carry revisions until all predictions are frozen.
        target = [doc for doc in original if doc["fold"] == fold]
        source = [doc for doc in audited if doc["fold"] != fold]
        if not source:
            raise ValueError(f"No source audits for outer fold {fold}")
        source_props = {doc["doc_id"]: props[doc["doc_id"]] for doc in source}
        fold_dir = cache / "folds" / f"fold_{fold}"
        marker = fold_dir / "cache_manifest.json"
        provenance = {
            "settings": settings, "fold": fold, "source_data_sha256": digest(source),
            "source_pi_audit": {str(key): value for key, value in source_props.items()},
        }
        if marker.is_file() and (fold_dir / "best.pt").is_file() and all(
            (cache / "docs" / f"{doc['doc_id']}.npz").is_file() for doc in target
        ):
            cached = read_json(marker)
            if cached["provenance"] == provenance:
                fold_rates[str(fold)] = cached["b_del"]
                continue
        marker.unlink(missing_ok=True)

        deleted_s1 = total_s1 = 0
        for sample in dataset(source, tokenizer, rel2id, args, "paired"):
            observed = sample["orig_labels"][:, 1:].bool()
            revised = sample["rev_labels"][:, 1:].bool()
            total_s1 += int(observed.sum())
            deleted_s1 += int((observed & ~revised).sum())
        b_del = (deleted_s1 + 0.5) / (total_s1 + 1.0)
        teacher_args.output_dir = fold_dir
        model = fit_model(teacher_args, source, source_props, tokenizer, rel2id,
                          output_dir=fold_dir, initialization=initialization)
        model.eval()
        target_data = dataset(target, tokenizer, rel2id, args, "orig")
        with torch.inference_mode():
            for index, doc in enumerate(target):
                batch = microbatch(target_data, index)
                logits = forward(model, batch, args, bf16=False)["logits"].float()
                margin = logits[:, 1:] - logits[:, :1]
                m_d = (margin / args.temperature).sigmoid().cpu()
                m_d.masked_fill_(batch["orig_labels"][0][:, 1:].bool(), 1.0 - b_del)
                save_npz(cache / "docs" / f"{doc['doc_id']}.npz", m_d=m_d.numpy())
        del model
        fold_rates[str(fold)] = b_del
        save_json(marker, {"provenance": provenance, "b_del": b_del})

    del initialization
    diagnostics = audit_teacher_diagnostics(cache, dataset(audited, tokenizer, rel2id, args, "paired"))
    save_json(cache / "diagnostics.json", {**diagnostics, "b_del_by_fold": fold_rates})
    save_json(completion, {
        **visible_data_metadata(args, docs, props, rel2id),
        "method": "audit_finetuned_teachers", "settings": settings,
    })
    print(cache)


def train_oof_teachers(args):
    """Train one original-label teacher per fold and write held-out features."""
    docs, _ = training_pool(args, "atlop_orig")
    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    cache = teacher_cache_path(args)
    metadata = {
        "original_pool_sha256": digest(docs), "rel2id": rel2id,
        "model_name_or_path": args.model_name_or_path, "seed": args.seed,
        "dev_track": args.dev_track, "pair_emb_dim": args.pair_emb_dim,
        "max_seq_length": args.max_seq_length, "epochs": args.epochs,
        "max_updates": args.max_updates, "grad_accum": args.grad_accum,
        "encoder_lr": args.encoder_lr, "head_lr": args.head_lr,
        "grad_checkpointing": args.grad_checkpointing, "bf16": args.bf16,
        "grad_clip": args.grad_clip, "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
    }
    folds = {doc["fold"] for doc in docs}
    if folds != set(range(5)):
        raise ValueError("Expected five nonempty outer folds")
    views = list(combinations(sorted(folds), 2))

    def view_dirs(excluded):
        name = "fold_" + "_".join(map(str, excluded))
        work = cache / name
        return work, cache / "docs" if len(excluded) == 1 else work / "docs"

    def view_complete(excluded):
        work, output = view_dirs(excluded)
        return (work / "cache_manifest.json").is_file() and all(
            (output / f"{doc['doc_id']}.npz").is_file()
            for doc in docs if doc["fold"] in excluded
        )

    completion = cache / "manifest.json"
    if completion.exists():
        if read_json(completion)["settings"] != metadata:
            raise ValueError(f"OOF cache at {cache} uses different data or settings")
        if all(view_complete(excluded) for excluded in views):
            print(cache)
            return
        completion.unlink()

    teacher_args = copy(args)
    teacher_args.variant = "atlop_orig"
    teacher_args.budget = 0.0
    teacher_args.init_checkpoint = None
    teacher_args.save_update = None
    provenance = {}
    for excluded in views:
        fold_dir, features_dir = view_dirs(excluded)
        fold_complete = fold_dir / "cache_manifest.json"
        test = [doc for doc in docs if doc["fold"] in excluded]
        if view_complete(excluded):
            cached = read_json(fold_complete)
            if cached["settings"] != metadata:
                raise ValueError(f"OOF fold cache at {fold_dir} uses different data or settings")
            provenance[fold_dir.name] = cached["checkpoint_sha256"]
            continue

        train_docs = [doc for doc in docs if doc["fold"] not in excluded]
        model = fit_model(teacher_args, train_docs, {}, tokenizer, rel2id, output_dir=fold_dir)
        model.eval()
        data = dataset(test, tokenizer, rel2id, args, "orig")
        projection = None
        with torch.inference_mode():
            for index, doc in enumerate(test):
                batch = microbatch(data, index)
                result = forward(model, batch, args, bf16=False, pair_emb=True)
                emb = result["pair_emb"].float().cpu().numpy()
                if emb.shape[1] > args.pair_emb_dim:
                    if projection is None:
                        generator = np.random.default_rng(args.seed)
                        projection = generator.standard_normal(
                            (emb.shape[1], args.pair_emb_dim), dtype=np.float32,
                        ) / math.sqrt(args.pair_emb_dim)
                    emb = emb @ projection
                save_npz(
                    features_dir / f"{doc['doc_id']}.npz",
                    logits=result["logits"].float().cpu().numpy().astype(np.float16),
                    pair_emb=emb.astype(np.float16), fold=np.int64(doc["fold"]),
                    hts=np.asarray(batch["hts"][0], dtype=np.int32).reshape(-1, 2),
                )
        checkpoint_hash = file_digest(fold_dir / "best.pt")
        provenance[fold_dir.name] = checkpoint_hash
        save_json(fold_complete, {"settings": metadata, "checkpoint_sha256": checkpoint_hash})
        del model
    save_json(completion, {"settings": metadata, "fold_checkpoint_sha256": provenance})
    print(cache)


def evaluate(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if args.dev_track is None:
        args.dev_track = config["dev_track"]
    if args.dev_track != config["dev_track"]:
        raise ValueError("Evaluation dev track must match the checkpoint")
    if args.eval_split is None:
        if args.dev_track == "zero_extra_dev":
            raise ValueError("Zero-Extra-Dev scoring requires an explicit --eval-split test_sealed")
        args.eval_split = args.dev_track
    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    if config["rel2id"] != rel2id:
        raise ValueError("Checkpoint uses a different relation ID mapping")
    for key in ("model_name_or_path", "max_seq_length", "variant", "max_pred_per_pair"):
        setattr(args, key, config[key])
    args.grad_checkpointing = False
    gold, aligned = evaluation_data(args, args.eval_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = new_model(args, rel2id)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    preds, metrics = score_predictions(model, gold, aligned, tokenizer, rel2id, args)
    metrics.update(eval_split=args.eval_split, checkpoint_sha256=file_digest(args.checkpoint),
                   gold_sha256=digest(gold))
    output_dir = args.output_dir or args.checkpoint.parent / args.eval_split
    filename = "test_predictions.json" if args.eval_split == "test_sealed" else "dev_predictions.json"
    save_json(output_dir / filename, preds)
    save_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def compare(args):
    metrics = [read_json(path / "metrics.json") for path in (args.predictions_a, args.predictions_b)]
    splits = {m["eval_split"] for m in metrics}
    if len(splits) != 1 or None in splits:
        raise ValueError("Both prediction directories must contain scores for the same split")
    split = next(iter(splits))
    if args.eval_split is not None and args.eval_split != split:
        raise ValueError("Requested split differs from the prediction split")
    if args.dev_track is None:
        args.dev_track = split
    gold, _ = evaluation_data(args, split)
    gold_hash = digest(gold)
    if any(m.get("gold_sha256", gold_hash) != gold_hash for m in metrics):
        raise ValueError("Prediction directories were scored on different gold documents")
    filename = "test_predictions.json" if split == "test_sealed" else "dev_predictions.json"
    preds_a, preds_b = [read_json(path / filename) for path in (args.predictions_a, args.predictions_b)]
    result = paired_bootstrap(preds_a, preds_b, gold, n_resamples=args.n_resamples, seed=args.seed)

    def points(value):
        return f"{100 * value:.3f}" if value is not None else "NA"

    print("| Comparison | F1 A | F1 B | Δ F1 (points) | Paired 95% CI (points) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    print(f"| A − B | {points(metrics[0]['f1'])} | {points(metrics[1]['f1'])} | "
          f"{points(result['delta_f1'])} | "
          f"[{points(result['ci_low'])}, {points(result['ci_high'])}] |")
    return result


class TeacherView:
    """Read a single nested teacher's per-document features on demand."""

    def __init__(self, directory, folds, by_id):
        self.directory = directory
        self.folds = folds
        self.by_id = by_id

    def __getitem__(self, doc_id):
        doc = self.by_id[doc_id]
        with np.load(self.directory / f"{doc_id}.npz", allow_pickle=False) as cache:
            if int(cache["fold"]) != doc["fold"] or doc["fold"] not in self.folds:
                raise ValueError(f"Teacher cache fold mismatch for document {doc_id}")
            if not np.array_equal(cache["hts"], doc["hts"]):
                raise ValueError(f"Teacher cache candidate order mismatch for document {doc_id}")
            return {"teacher_logits": cache["logits"], "pair_emb": cache["pair_emb"]}


def fit_imputer(args):
    """Fit each imputer without target-fold revisions and score OOF audit predictions."""
    docs, props = training_pool(args, "soft_atloss")
    rel2id = load_rel2id(args.data_dir / "rel2id.json")
    teacher_cache = teacher_cache_path(args)
    metadata = imputer_metadata(args, docs, props, rel2id, teacher_cache)
    settings = read_json(teacher_cache / "manifest.json")["settings"]
    originals = [{k: v for k, v in doc.items() if k != "rev_labels"} for doc in docs]
    if settings["original_pool_sha256"] != digest(originals) or settings["rel2id"] != rel2id:
        raise ValueError("Teacher cache does not match this original-label pool")
    args.max_seq_length = settings["max_seq_length"]
    tokenizer = AutoTokenizer.from_pretrained(settings["model_name_or_path"])
    cache = imputer_cache_path(args)
    completion = cache / "manifest.json"
    if completion.exists():
        if read_json(completion) != metadata:
            raise ValueError(f"Imputer cache at {cache} uses different data or teacher features")
        if (cache / "lambda_r.npz").is_file() and (cache / "diagnostics.json").is_file() and all(
            (cache / "docs" / f"{doc['doc_id']}.npz").is_file() for doc in docs
        ):
            print(cache)
            return
        completion.unlink()

    data = dataset(docs, tokenizer, rel2id, args, "paired")
    records, revised_by_id = [], {}
    counts_by_fold = [Counter() for _ in range(5)]
    for index, doc in enumerate(docs):
        sample = data[index]
        doc_id, fold = doc["doc_id"], doc["fold"]
        counts_by_fold[fold].update(label["r"] for label in doc["orig_labels"])
        records.append({
            "doc_id": doc_id,
            "fold": fold,
            "orig_labels": sample["orig_labels"].numpy().astype(bool),
            "hts": np.asarray(sample["hts"], dtype=np.int32).reshape(-1, 2),
            "pair_meta": {
                key: np.fromiter((row[key] for row in sample["pair_meta"]), dtype=np.int32)
                for key in ("min_sent_dist", "cooccur", "h_mentions", "t_mentions", "doc_sents")
            },
        })
        if doc_id in props:
            revised_by_id[doc_id] = sample["rev_labels"].numpy().astype(bool)
    by_id = {record["doc_id"]: record for record in records}
    teacher_views = {
        frozenset((a, b)): TeacherView(
            teacher_cache / f"fold_{a}_{b}" / "docs", {a, b}, by_id,
        )
        for a, b in combinations(range(5), 2)
    }

    lambdas, diagnostics = [], {}
    for fold in range(5):
        frequencies = sum((counts for k, counts in enumerate(counts_by_fold) if k != fold), Counter())
        rel_freqs = np.zeros(len(rel2id), dtype=np.float32)
        for pid, count in frequencies.items():
            rel_freqs[rel2id[pid]] = count
        source_props = {key: pi for key, pi in props.items() if by_id[key]["fold"] != fold}
        inputs = [
            dict(record, rev_labels=revised_by_id[record["doc_id"]])
            if record["doc_id"] in source_props else record
            for record in records
        ]
        imputer = ContextualOOFImputer(
            seed=args.seed, variance_mode="gradient", core=args.margin_core, tail=args.margin_tail,
        )
        posteriors, weights = imputer.fit_fold(
            inputs, fold, rel_freqs, audit_probabilities=source_props, teacher_views=teacher_views,
        )
        if set(posteriors) != {r["doc_id"] for r in records if r["fold"] == fold}:
            raise ValueError(f"Incomplete imputer predictions for fold {fold}")
        if weights.shape != (len(rel2id) - 1,) or not np.all((0 <= weights) & (weights <= 1)):
            raise ValueError(f"Invalid shrinkage coefficients for fold {fold}")
        lambdas.append(weights)
        scores, targets, sample_weights = [], [], []
        for doc_id, probability in posteriors.items():
            if probability.shape != by_id[doc_id]["orig_labels"][:, 1:].shape or not np.all(
                (0 <= probability) & (probability <= 1)
            ):
                raise ValueError(f"Invalid imputation for document {doc_id}")
            save_npz(cache / "docs" / f"{doc_id}.npz", m_d=probability.astype(np.float32))
            if doc_id in props and probability.size:
                scores.append(probability.ravel())
                targets.append(revised_by_id[doc_id][:, 1:].ravel())
                sample_weights.append(np.full(probability.size, 1 / props[doc_id]))
        if scores:
            scores = np.concatenate(scores)
            targets = np.concatenate(targets)
            sample_weights = np.concatenate(sample_weights)
            diagnostics[str(fold)] = {
                "brier": float(np.average(np.square(scores - targets), weights=sample_weights)),
                "auprc": float(average_precision_score(targets, scores, sample_weight=sample_weights))
                if targets.any() else None,
                "positive_candidates": int(targets.sum()),
                "candidates": scores.size,
                "weight_sum": float(sample_weights.sum()),
            }
    save_npz(cache / "lambda_r.npz", lambda_r=np.stack(lambdas))
    save_json(cache / "diagnostics.json", {
        "folds": diagnostics,
        "oof_brier": weighted_fold_metric(diagnostics, "brier"),
        "oof_auprc_fold_weighted": weighted_fold_metric(diagnostics, "auprc"),
    })
    save_json(completion, metadata)
    print(cache)


def weighted_fold_metric(folds, key):
    results = [(metrics[key], metrics["weight_sum"]) for metrics in folds.values()
               if metrics[key] is not None]
    if not results:
        return None
    return sum(value * weight for value, weight in results) / sum(weight for _, weight in results)
