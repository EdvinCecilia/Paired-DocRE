"""Adaptive-threshold objectives and paired-audit training losses."""

import torch
import torch.nn.functional as F


# Leave headroom for both the exponential sums and the backward of their ratios.
_EXP_MARGIN_LIMIT = 20.0


def _scores(logits):
    return logits if logits.dtype == torch.float64 else logits.float()


def _relations(values, logits):
    """Accept relation columns with or without the leading TH column."""
    return values[..., 1:] if values.shape[-1] == logits.shape[-1] else values


def at_loss(logits, labels, reduction="mean"):
    """Official ATLOP objective, with a sum over positive relations."""
    positive, negative = _hard_terms(logits, labels)
    losses = (positive + negative).sum(-1)
    if reduction == "none":
        return losses
    if reduction == "mean":
        return losses.mean()
    if reduction == "sum":
        return losses.sum()
    raise ValueError(f"Unknown reduction: {reduction!r}")


def bounded_margin(delta, core=6.0, tail=2.0):
    """Smoothly saturate outside the identity interval, as in Eq. (6)."""
    if core < 0 or tail <= 0:
        raise ValueError("core must be nonnegative and tail must be positive")
    magnitude = delta.abs()
    saturated = delta.sign() * (core + tail * ((magnitude - core) / tail).tanh())
    return torch.where(magnitude <= core, delta, saturated)


_bound_margin = bounded_margin


def soft_bce_loss(logits, targets, pos_weight=1.0, bounded_margin=False,
                  margin_B=6.0, margin_D=2.0):
    """Mean weighted BCE over pairs and relations, using relation logits minus TH.

    The loss is affine in each target, so its conditional expectation depends
    exactly on the marginal m. For 0 < m < 1 its stationary margin is
    log(pos_weight * m / (1 - m)), before any optional margin saturation.
    """
    scores = _scores(logits)
    delta = scores[..., 1:] - scores[..., :1]
    if bounded_margin:
        delta = _bound_margin(delta, margin_B, margin_D)
    q = _relations(torch.as_tensor(targets, device=delta.device, dtype=delta.dtype),
                   logits).detach()
    if q.shape != delta.shape:
        raise ValueError("Soft-BCE targets must supply one probability per pair and relation")
    return (pos_weight * q * F.softplus(-delta) + (1.0 - q) * F.softplus(delta)).mean()


def _exp_terms(delta, m):
    mass = delta.exp()
    positive_mass = m * mass
    zero = torch.zeros_like(delta[..., :1])
    left = torch.cat((zero, positive_mass[..., :-1].cumsum(-1)), dim=-1)
    right = torch.cat(
        (positive_mass[..., 1:].flip((-1,)).cumsum(-1).flip((-1,)), zero), dim=-1
    )
    positive = m * torch.log1p((1.0 + left + right) / mass)
    negative_mass = (1.0 - m) * mass
    total = negative_mass.sum(-1, keepdim=True)
    safe_total = torch.where(total > 0, total, 1.0)
    return positive, (negative_mass / safe_total) * torch.log1p(total)


def _log_terms(delta, m):
    # The same exclusive sums in log space for margins outside exp's safe range.
    log_positive = delta + m.log()
    no_mass = torch.finfo(delta.dtype).min
    log_positive = log_positive.masked_fill(m == 0, no_mass)
    zero = torch.zeros_like(delta[..., :1])  # log of TH mass
    left = torch.cat((zero, log_positive[..., :-1]), -1).logcumsumexp(-1)
    # Include TH only once. The final suffix has zero mass.
    suffix = log_positive[..., 1:].flip((-1,)).logcumsumexp(-1).flip((-1,))
    right_only = torch.cat((suffix, torch.full_like(zero, no_mass)), -1)
    positive = m * F.softplus(torch.logaddexp(left, right_only) - delta)

    neg_probs = 1.0 - m
    log_negative = (delta + neg_probs.log()).masked_fill(neg_probs == 0, -torch.inf)
    log_denominator = torch.cat((zero, log_negative), -1).logsumexp(-1, keepdim=True)
    # Center by the largest active negative to avoid underflow in the shares.
    max_negative = log_negative.amax(-1, keepdim=True)
    max_negative = torch.where(torch.isfinite(max_negative), max_negative, 0.0)
    shares = (log_negative - max_negative).exp()
    shares = shares / shares.sum(-1, keepdim=True).clamp_min(1.0)
    return positive, shares * log_denominator


def _unbounded_terms(delta, m):
    # Match the bounded component arithmetic in its core and use the
    # log-domain path on extreme rows to avoid overflow.
    use_exp = (delta.abs() <= _EXP_MARGIN_LIMIT).all(dim=-1, keepdim=True)
    exp_pos, exp_neg = _exp_terms(torch.where(use_exp, delta, 0.0), m)
    log_pos, log_neg = _log_terms(torch.where(use_exp, 0.0, delta), m)
    return torch.where(use_exp, exp_pos, log_pos), torch.where(use_exp, exp_neg, log_neg)


def _hard_terms(logits, labels):
    scores = _scores(logits)
    hard = _relations(labels, logits).detach().bool().to(scores)
    return _unbounded_terms(scores[..., 1:] - scores[..., :1], hard)


def pair_components(logits, rel_probs, core=6.0, tail=2.0, use_bounded=True):
    """Return the FP32 positive and path-integral negative loss by relation."""
    scores = logits.float()
    probabilities = torch.as_tensor(rel_probs, device=logits.device, dtype=torch.float32)
    m = _relations(probabilities, logits).detach()
    delta = scores[..., 1:] - scores[..., :1]
    if use_bounded:
        delta = bounded_margin(delta, core, tail)
        positive, negative = (_exp_terms(delta, m) if core + tail <= _EXP_MARGIN_LIMIT
                              else _unbounded_terms(delta, m))
    else:
        positive, negative = _unbounded_terms(delta, m)
    return positive + negative


def soft_at_loss(logits, rel_probs, core=6.0, tail=2.0, use_bounded=True):
    return pair_components(logits, rel_probs, core, tail, use_bounded).sum(-1)


def dr_step_loss(control_full, hard_audit, control_audit, pi_audit, audit_rate):
    """Dual-stream Eq. (7) on document scalars that include target weights."""
    full = control_full.mean()
    if hard_audit.numel() == 0:
        return full
    return full + audit_rate * ((hard_audit - control_audit) / pi_audit).mean()


def neg_downweight_at_loss(logits, labels, neg_weight=0.5):
    positive, negative = _hard_terms(logits, labels)
    return (positive + neg_weight * negative).sum(-1).mean()


def pa_fn_margin_loss(logits, orig_labels, rev_labels, margin=1.0, alpha=0.5):
    """Add the SPO-PA hinge on each audited pair's mean omitted-relation gap."""
    scores = _scores(logits)
    omitted = _relations(rev_labels, logits).bool() & ~_relations(orig_labels, logits).bool()
    count = omitted.sum(-1)
    delta = scores[..., 1:] - scores[..., :1]
    gap = delta.masked_fill(~omitted, 0.0).sum(-1) / count.clamp_min(1)
    penalty = (margin - gap).relu().masked_fill(count == 0, 0.0)
    return at_loss(logits, rev_labels) + alpha * penalty.mean()


def ssr_pu_loss(logits, labels, prior_vec, beta=0.0):
    """Prior-shift nnPU risk with SSR-PU's squared ranking surrogate."""
    scores = _scores(logits)
    delta = scores[..., 1:] - scores[..., :1]
    positive = _relations(labels, logits).bool()
    prior = _relations(prior_vec, logits).to(delta).clamp(0.0, 1.0)
    positive_count = positive.sum(0)
    unlabeled_count = (~positive).sum(0)
    observed_rate = positive_count / max(1, delta.shape[0])
    unlabeled_prior = ((prior - observed_rate) / (1.0 - observed_rate).clamp_min(1e-7))
    unlabeled_prior = unlabeled_prior.clamp(0.0, 1.0)
    # Use the limiting unlabeled coefficient 1 - observed_rate when prior -> 1.
    scale = torch.where(prior >= observed_rate, 1.0 - observed_rate, 1.0 - prior)
    pos_loss = (delta - 0.25).square() / 4
    neg_loss = (delta + 0.25).square() / 4
    pos_risk = prior * (pos_loss * positive).sum(0) / positive_count.clamp_min(1)
    neg_on_pos = (neg_loss * positive).sum(0) / positive_count.clamp_min(1)
    neg_on_unlabeled = (neg_loss * ~positive).sum(0) / unlabeled_count.clamp_min(1)
    neg_risk = scale * (neg_on_unlabeled - unlabeled_prior * neg_on_pos)
    return (pos_risk + neg_risk.clamp_min(-beta)).sum()


def paired_forward_bce_loss(logits, obs_labels, a_vec, b_vec):
    """Forward BCE with a=P(S=1|Y=1), b=P(S=1|Y=0)."""
    scores = _scores(logits)
    delta = scores[..., 1:] - scores[..., :1]
    a = _relations(a_vec, logits).to(delta)
    b = _relations(b_vec, logits).to(delta)
    observed = _relations(obs_labels, logits).bool()
    clean_pos = torch.where(observed, a, 1.0 - a)
    clean_neg = torch.where(observed, b, 1.0 - b)
    tiny = torch.finfo(delta.dtype).tiny
    log_prob = torch.logaddexp(
        clean_pos.clamp_min(tiny).log() + F.logsigmoid(delta),
        clean_neg.clamp_min(tiny).log() + F.logsigmoid(-delta),
    )
    return -log_prob.mean()


def decode_atlop(logits, num_labels=97, max_pred_per_pair=4):
    """Select relations strictly above TH and break cutoff ties via top-k."""
    if logits.shape[-1] != num_labels:
        raise ValueError("num_labels must match the number of logit columns")
    relations = logits[..., 1:]
    above_th = relations > logits[..., :1]
    if 0 < max_pred_per_pair < relations.shape[-1]:
        indices = relations.topk(max_pred_per_pair, dim=-1).indices
        top = torch.zeros_like(above_th).scatter_(-1, indices, True)
        above_th = above_th & top
    return torch.cat((~above_th.any(-1, keepdim=True), above_th), dim=-1).to(logits.dtype)
