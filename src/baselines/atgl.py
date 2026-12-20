"""Adaptive-Threshold Global Loss (Xu et al., ACL 2026, Eq. 6)."""

import math

import torch
import torch.nn.functional as F

from ..losses import bounded_margin


def _inputs(logits, rel_probs, alpha):
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [pairs, TH + relations]")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    scores = logits.double() if logits.dtype == torch.float64 else logits.float()
    m = torch.as_tensor(rel_probs, device=scores.device, dtype=scores.dtype).detach()
    if m.shape == scores.shape:
        m = m[:, 1:]
    if m.shape != scores[:, 1:].shape:
        raise ValueError("rel_probs must align with the logit rows and relation columns")
    return scores, m


def dr_atgl_components(logits, rel_probs, alpha=16.5, *, core=6.0, tail=2.0,
                       use_bounded=True):
    """Return one component per non-TH relation for use with dr_step_loss.

    ATGL's normalizer is label-independent, so the soft result is the exact
    conditional expected loss for calibrated relation marginals. Allocate the
    TH NLL across relations in proportion to their exponential margin mass.
    Use the same margin transform for hard labels and both control streams.
    """
    scores, m = _inputs(logits, rel_probs, alpha)
    delta = scores[:, 1:] - scores[:, :1]
    if use_bounded:
        delta = bounded_margin(delta, core, tail)
    nll = -F.log_softmax(torch.cat((torch.zeros_like(scores[:, :1]), delta), dim=-1), dim=-1)
    return nll[:, :1] * delta.softmax(dim=-1) + alpha * m * nll[:, 1:]


def atgl_loss(logits, labels, alpha=16.5, reduction="mean"):
    """Global log-softmax with the reference Re-DocRED positive weight."""
    scores, positive = _inputs(logits, labels, alpha)
    nll = -F.log_softmax(scores, dim=-1)
    losses = nll[:, 0] + alpha * (positive * nll[:, 1:]).sum(-1)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.sum() / max(1, losses.numel())
    raise ValueError(f"Unknown reduction: {reduction!r}")
