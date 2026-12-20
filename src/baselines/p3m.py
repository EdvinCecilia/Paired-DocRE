"""P³M (Wang et al., AAAI 2024) with an optional paired-audit prior."""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..model import ATLOPModel


def estimate_paired_priors(orig_by_doc: Mapping, revised_by_doc: Mapping,
                           inclusion_probabilities: Mapping, *, prior_multiple=3.0):
    """Return (observed, clean) non-TH priors over candidate pairs.

    Inputs use the contract's leading NA column. Supply weak labels from the
    permitted population and revised tensors only for the visible audited IDs.
    The clean prior is the weak-label total plus the HT sum of paired changes,
    divided by the known number of candidate pairs. Project to the PU model's
    feasible interval [observed, 1]. Use the paper's multiplier at zero budget.
    """
    if not orig_by_doc or revised_by_doc.keys() != inclusion_probabilities.keys():
        raise ValueError("provide a weak pool and a propensity for each revised document")
    weak_total = correction = None
    pair_count = 0
    for doc_id, weak in orig_by_doc.items():
        weak = torch.as_tensor(weak).detach().to(device="cpu", dtype=torch.float64)
        if weak.ndim != 2 or weak.shape[1] < 2:
            raise ValueError("weak labels must have shape [pairs, NA + relations]")
        observed = weak[:, 1:].sum(0)
        if weak_total is None:
            weak_total = torch.zeros_like(observed)
            correction = torch.zeros_like(observed)
        if observed.shape != weak_total.shape:
            raise ValueError("all documents must use the same relation space")
        weak_total += observed
        pair_count += len(weak)
        if doc_id in revised_by_doc:
            revised = torch.as_tensor(revised_by_doc[doc_id]).detach().to(weak)
            pi = float(inclusion_probabilities[doc_id])
            if revised.shape != weak.shape or not 0 < pi <= 1:
                raise ValueError("revised rows must align with weak rows and have positive pi")
            correction += (revised[:, 1:].sum(0) - observed) / pi
    if revised_by_doc.keys() - orig_by_doc.keys() or not pair_count:
        raise ValueError("audited IDs must belong to a pool with candidate pairs")
    observed = weak_total / pair_count
    clean = ((weak_total + correction) / pair_count if revised_by_doc
             else prior_multiple * observed)
    return observed.float(), clean.maximum(observed).clamp_max(1).float()


def p3m_pu_loss(logits, labels, observed_prior, clean_prior, *, scale=10.0,
                 beta=0.0, gamma=1.0, trusted=None):
    """Class-weighted prior-shift PU risk using cosine similarities as logits.

    The reference nnPU update reverses the negative-risk gradient below beta.
    Each optional trusted row supplies supervised positive and negative terms.
    Priors refer to the weak-label population used for the PU branch.
    """
    if logits.ndim != 2 or logits.shape[1] < 2 or labels.shape != logits.shape:
        raise ValueError("logits and labels must align and include NA in column zero")
    scores = logits if logits.dtype == torch.float64 else logits.float()
    positive = labels.to(device=scores.device)[:, 1:].bool()
    observed = torch.as_tensor(observed_prior, device=scores.device, dtype=scores.dtype).detach()
    clean = torch.as_tensor(clean_prior, device=scores.device, dtype=scores.dtype).detach()
    if observed.shape != (positive.shape[1],) or clean.shape != observed.shape:
        raise ValueError("priors must have one entry per non-NA relation")
    if not ((0 <= observed) & (observed <= clean) & (clean <= 1)).all():
        raise ValueError("priors must satisfy 0 <= observed <= clean <= 1")
    if trusted is None:
        trusted = torch.zeros(len(scores), dtype=torch.bool, device=scores.device)
    else:
        trusted = torch.as_tensor(trusted, dtype=torch.bool, device=scores.device)
        if trusted.shape != (len(scores),):
            raise ValueError("trusted must contain one flag per pair")
    weak_positive = positive & ~trusted[:, None]
    unlabeled = ~positive & ~trusted[:, None]
    gap = scale * (scores[:, 1:] - scores[:, :1])
    pos_loss, neg_loss = F.softplus(-gap), F.softplus(gap)
    n_pos = weak_positive.sum(0).clamp_min(1)
    # Algebraic form of prior-shift correction, including its endpoint limits.
    neg_risk = ((1 - observed) * (neg_loss * unlabeled).sum(0)
                / unlabeled.sum(0).clamp_min(1)
                - (clean - observed) * (neg_loss * weak_positive).sum(0) / n_pos)
    class_weighted_prior = (clean * (1 - clean)).sqrt()
    pos_risk = class_weighted_prior * (pos_loss * weak_positive).sum(0) / n_pos
    weak_risk = torch.where(neg_risk < beta, -gamma * neg_risk, pos_risk + neg_risk)
    trusted_risk = (torch.where(positive, pos_loss, neg_loss) * trusted[:, None]).sum()
    return (weak_risk.sum() * (~trusted).sum() + trusted_risk) / max(1, len(scores))


class P3MHead(nn.Module):
    """Grouped bilinear pair projection followed by cosine prototype scores."""

    def __init__(self, input_dim, metric_dim, num_labels, prototype_dim=None):
        super().__init__()
        prototype_dim = metric_dim if prototype_dim is None else prototype_dim
        self.pair_projection = nn.Linear(input_dim, metric_dim)
        self.relations = nn.Embedding(num_labels, prototype_dim)
        self.prototype_projection = nn.Linear(prototype_dim, metric_dim)

    def prototypes(self):
        return F.normalize(self.prototype_projection(self.relations.weight).float(), dim=-1)

    def forward(self, features):
        pair_vectors = F.normalize(self.pair_projection(features).float(), dim=-1)
        return pair_vectors @ self.prototypes().T


def p3m_mixup_loss(cosine_logits, labels, na_similarities, lam, *, scale=10.0):
    """Mix unit pair vectors with the NA prototype via linearity of cosine scores.

    The mixed vector is scored without re-normalizing, as in the authors'
    prototype mixup. Return the sum of per-relation mean interpolated NLLs.
    """
    if cosine_logits.shape != labels.shape or cosine_logits.ndim != 2:
        raise ValueError("labels must match the cosine logits")
    scores = cosine_logits.double() if cosine_logits.dtype == torch.float64 else cosine_logits.float()
    na_similarities = na_similarities.to(scores).reshape(-1)
    if na_similarities.shape != (scores.shape[1],):
        raise ValueError("provide NA's cosine similarity against each prototype")
    lam = torch.as_tensor(lam, device=scores.device, dtype=scores.dtype)
    positive = labels.to(device=cosine_logits.device)[:, 1:].bool()
    mixed = lam * scores + (1 - lam) * na_similarities
    gap = scale * (mixed[:, 1:] - mixed[:, :1])
    losses = lam * F.softplus(-gap) + (1 - lam) * F.softplus(gap)
    return ((losses * positive).sum(0) / positive.sum(0).clamp_min(1)).sum()


class P3MModel(ATLOPModel):
    """ATLOP encoder with a trainable P³M head and stochastic second encoder view."""

    def __init__(self, model_name_or_path, num_labels=97, *, dropout_rate=0.2, **kwargs):
        if not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1)")
        super().__init__(model_name_or_path, num_labels=num_labels, **kwargs)
        config = self.encoder.config
        config.hidden_dropout_prob = dropout_rate
        # BERT and RoBERTa use separate dropout for attention probabilities.
        for name, module in self.encoder.named_modules():
            if isinstance(module, nn.Dropout) and not name.endswith("attention.self.dropout"):
                module.p = dropout_rate
        self.bilinear = P3MHead(self.emb_size * self.block_size, self.emb_size,
                                num_labels, config.hidden_size)

    def training_loss(self, model_inputs, labels, observed_prior, clean_prior, *,
                      trusted=None, positive_dropout=True, mixup_rate=0.05,
                      mixup_alpha=1.0, scale=10.0, beta=0.0, gamma=1.0):
        """Return the scalar objective and original-view logits in the usual dict."""
        result = self(**model_inputs)
        scores = result["logits"]
        labels = labels.to(device=scores.device)
        logits, targets = scores, labels
        if self.training and positive_dropout and labels[:, 1:].any():
            second_view = self(**model_inputs)["logits"]
            positive_rows = labels[:, 1:].bool().any(-1)
            logits = torch.cat((scores, second_view[positive_rows]))
            targets = torch.cat((labels, labels[positive_rows]))
            if trusted is not None:
                trusted = torch.as_tensor(trusted, dtype=torch.bool, device=scores.device)
                trusted = torch.cat((trusted, trusted[positive_rows]))

        loss = p3m_pu_loss(logits, targets, observed_prior, clean_prior, scale=scale,
                           beta=beta, gamma=gamma, trusted=trusted)
        if self.training and mixup_rate:
            prototypes = self.bilinear.prototypes()
            na_scores = prototypes[:1] @ prototypes.T
            alpha = torch.as_tensor(mixup_alpha, device=scores.device, dtype=torch.float32)
            lam = torch.distributions.Beta(alpha, alpha).sample()
            loss = loss + mixup_rate * p3m_mixup_loss(
                logits, targets, na_scores, lam, scale=scale,
            )
        return {**result, "loss": loss}
