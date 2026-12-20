"""Document-cross-fitted contextual probabilities and power tuning."""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, xlogy
from threadpoolctl import threadpool_limits
import torch

from .losses import pair_components


def _array(values):
    if isinstance(values, torch.Tensor):
        return values.detach().float().cpu().numpy()
    return np.asarray(values)


def _relation_array(labels, num_relations):
    labels = _array(labels)
    if labels.shape[-1] == num_relations + 1:
        return labels[..., 1:]
    if labels.shape[-1] != num_relations:
        raise ValueError("Expected one column per relation, with an optional TH column")
    return labels


def extract_pair_features(pair_meta, teacher_logits, orig_labels, rel_freqs, pair_emb=None):
    """Return float32 features [pair, relation, feature] in candidate order.

    Pair metadata can be column arrays (with scalar document fields) or a
    sequence of row mappings. Original labels can include the leading TH.
    """
    scores = _array(teacher_logits).astype(np.float32, copy=False)
    n_pairs, n_labels = scores.shape
    n_rel = n_labels - 1
    seen = _relation_array(orig_labels, n_rel)
    frequencies = _relation_array(rel_freqs, n_rel)
    if seen.shape != (n_pairs, n_rel) or frequencies.shape != (n_rel,):
        raise ValueError("Original labels and relation frequencies must align with teacher logits")

    margin = scores[:, 1:] - scores[:, :1]
    probability = expit(margin)
    entropy = -(xlogy(probability, probability) + xlogy(1 - probability, 1 - probability))
    # Rank relative to the TH-inclusive score list, with stable relation order for ties.
    rank = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1, kind="stable")
    rank_gap = (rank[:, :1] - rank[:, 1:]) / n_rel
    pair_columns = []
    for name in ("min_sent_dist", "cooccur", "h_mentions", "t_mentions", "doc_sents"):
        if isinstance(pair_meta, Mapping):
            value = _array(pair_meta[name])
        else:
            value = np.asarray([row[name] for row in pair_meta])
        pair_columns.append(np.broadcast_to(value, (n_pairs,)))
    pair_columns.extend((entropy.mean(axis=1), seen.sum(axis=1)))
    pair_features = np.column_stack(pair_columns).astype(np.float32)
    if pair_emb is not None:
        embedding = _array(pair_emb).astype(np.float32, copy=False)
        if embedding.ndim != 2 or embedding.shape[0] != n_pairs:
            raise ValueError("Embeddings must have one row per pair")
        pair_features = np.concatenate((pair_features, embedding), axis=1)

    features = np.empty((n_pairs, n_rel, 4 + pair_features.shape[1]), dtype=np.float32)
    features[..., 0] = margin
    features[..., 1] = rank_gap
    features[..., 2] = np.log1p(frequencies)
    features[..., 3] = seen
    features[..., 4:] = pair_features[:, None, :]
    return features


@dataclass
class _RidgeBranch:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    relation_bias: np.ndarray
    relation_slope: np.ndarray
    constant: float | None = None

    def predict(self, features):
        shape = features.shape[:2]
        if self.constant is not None:
            return np.full(shape, self.constant, dtype=np.float32)
        standardized = (features - self.mean) / self.scale
        return expit(
            self.intercept + standardized @ self.coef + self.relation_bias
            + standardized[..., 0] * self.relation_slope
        ).astype(np.float32)


class ContextualOOFImputer:
    """Fit and predict a single outer fold without accessing its revised labels.

    `fit_fold` takes tokenized document records with doc_id, fold, pair_meta and
    orig_labels. Pass audit_probabilities as {audited_doc_id: pi}, or supply pi
    on each audited record. Only those records can release rev_labels.

    `teacher_views` maps frozenset({outer_fold, source_fold}) to mappings of
    doc_id to {teacher_logits, pair_emb?}. Each cache is produced from original
    labels with both folds excluded. Alternatively supply teacher_logits and
    optional pair_emb on the documents for a frozen teacher independent of all
    supplied folds. Returns ({target_doc_id: m_d}, lambda_r).
    """

    def __init__(
        self, ridge=0.01, relation_ridge=0.02, negative_keep_rate=0.1, seed=0,
        sampling_correction="offset", kappa=10.0, variance_mode="loss",
        audit_design="stratified", core=6.0, tail=2.0,
    ):
        if ridge <= 0 or relation_ridge <= 0 or not 0 < negative_keep_rate <= 1:
            raise ValueError("Ridge penalties must be positive and keep rate must lie in (0, 1]")
        if sampling_correction not in {"offset", "ipw"}:
            raise ValueError("sampling_correction must be 'offset' or 'ipw'")
        if variance_mode not in {"loss", "gradient"} or audit_design not in {"stratified", "bernoulli"}:
            raise ValueError("Unknown variance mode or audit design")
        if kappa < 0:
            raise ValueError("kappa must be nonnegative")
        self.ridge = ridge
        self.relation_ridge = relation_ridge
        self.rho = negative_keep_rate
        self.seed = seed
        self.sampling_correction = sampling_correction
        self.kappa = kappa
        self.variance_mode = variance_mode
        self.audit_design = audit_design
        self.core, self.tail = core, tail

    def _training_rows(self, features, revised, pi, rng):
        # Retain all population Y=1; sample Y=0 independently with probability rho.
        keep = revised | (rng.random(revised.shape) < self.rho)
        return features[keep], np.nonzero(keep)[1], revised[keep], 1.0 / pi

    def _fit_branch(self, rows, observed, n_rel):
        features = np.concatenate([x[x[:, 3] == observed] for x, _, _, _ in rows])
        relation = np.concatenate([r[x[:, 3] == observed] for x, r, _, _ in rows])
        revised = np.concatenate([y[x[:, 3] == observed] for x, _, y, _ in rows])
        weight = np.concatenate([
            np.full(np.count_nonzero(x[:, 3] == observed), w) for x, _, _, w in rows
        ])
        target = (revised if observed == 0 else ~revised).astype(np.float64)
        # Sample log-odds of additions rise by -log(rho). Sample log-odds
        # of deletions fall by log(rho) because Y=0 is the event in that branch.
        offset = (2 * observed - 1) * np.log(self.rho)
        if self.sampling_correction == "ipw":
            weight[~revised] /= self.rho
            offset = 0.0
        positive_mass, total_mass = target @ weight, weight.sum()
        initial = logit((positive_mass + 0.5) / (total_mass + 1.0)) - offset
        d = features.shape[1]
        if not 0 < positive_mass < total_mass:
            prior = float(expit(initial)) if total_mass else 0.0
            return _RidgeBranch(np.zeros(d), np.ones(d), np.zeros(d), 0.0,
                                np.zeros(n_rel), np.zeros(n_rel), prior)

        weight /= total_mass
        mean = weight @ features
        x = features.astype(np.float64) - mean
        scale = np.sqrt(weight @ np.square(x))
        scale[scale < 1e-8] = 1.0
        x /= scale
        margin = x[:, 0]
        regularization = np.r_[0.0, np.full(d, self.ridge),
                               np.full(2 * n_rel, self.relation_ridge)]

        def objective(params):
            intercept, coef, bias, slope = np.split(params, (1, 1 + d, 1 + d + n_rel))
            score = intercept[0] + x @ coef + bias[relation] + slope[relation] * margin + offset
            error = weight * (expit(score) - target)
            loss = weight @ np.logaddexp(0.0, (1 - 2 * target) * score)
            gradient = np.r_[error.sum(), x.T @ error,
                             np.bincount(relation, weights=error, minlength=n_rel),
                             np.bincount(relation, weights=error * margin, minlength=n_rel)]
            return loss + 0.5 * (regularization * params) @ params, gradient + regularization * params

        start = np.zeros(1 + d + 2 * n_rel)
        start[0] = initial
        result = minimize(objective, start, jac=True, method="L-BFGS-B",
                          options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-7})
        if not result.success:
            raise RuntimeError(f"Imputer logistic fit failed: {result.message}")
        intercept, coef, bias, slope = np.split(result.x, (1, 1 + d, 1 + d + n_rel))
        return _RidgeBranch(mean, scale, coef, intercept[0], bias, slope)

    def _fit_branches(self, rows, n_rel):
        if not rows:
            return None
        return tuple(self._fit_branch(rows, observed, n_rel) for observed in (0, 1))

    @staticmethod
    def _predict(branches, features):
        if branches is None:
            # Without source audits use the observed labels as the control.
            return features[..., 3].copy()
        additions, deletions = (branch.predict(features) for branch in branches)
        return np.where(features[..., 3] == 0, additions, 1.0 - deletions)

    def _moments(self, logits, imputed, revised, directions):
        scores = torch.as_tensor(_array(logits).copy(), dtype=torch.float32)
        probabilities = torch.as_tensor(imputed, dtype=torch.float32)
        gold = torch.as_tensor(revised, dtype=torch.float32)

        def risk(values):
            soft = pair_components(values, probabilities, self.core, self.tail).mean(0)
            hard = pair_components(values, gold, self.core, self.tail).mean(0).sum()
            return hard, soft

        if directions is None:
            hard, soft = risk(scores)
            return hard.numpy()[None], soft.numpy()[None, :]

        def directional_derivative(direction):
            _, gradient = torch.func.jvp(risk, (scores,), (direction.expand_as(scores),))
            return gradient

        hard, soft = torch.vmap(directional_derivative)(directions)
        return hard.numpy(), soft.numpy()

    def _power(self, moments, n_rel):
        if not moments:
            return np.zeros(n_rel, dtype=np.float32)
        hard = np.stack([g for g, _, _, _ in moments]).astype(np.float64)
        soft = np.stack([v for _, v, _, _ in moments]).astype(np.float64)
        pi = np.asarray([p for _, _, p, _ in moments])
        weight = (1.0 - pi) / pi**2
        if self.audit_design == "stratified":
            strata = {}
            for idx, (_, _, _, stratum) in enumerate(moments):
                strata.setdefault(stratum, []).append(idx)
            for indices in strata.values():
                n = len(indices)
                if n < 2:
                    weight[indices] = 0.0
                    continue
                if not np.allclose(pi[indices], pi[indices[0]]):
                    raise ValueError("Stratified SRS requires a common pi within each stratum")
                hard[indices] -= hard[indices].mean(0)
                soft[indices] -= soft[indices].mean(0)
                weight[indices] *= n / (n - 1)
        doc_variation = np.square(soft).sum(1) * weight[:, None]
        diagonal = doc_variation.sum(0)
        covariance = np.einsum("d,dq,dqr->r", weight, hard, soft)
        global_variance = np.einsum("d,dq,dq->", weight, soft.sum(-1), soft.sum(-1))
        eps = 1e-12
        global_power = np.clip(covariance.sum() / global_variance, 0, 1) if global_variance > eps else 0.0
        n_eff = diagonal**2 / np.maximum(np.square(doc_variation).sum(0), eps**2)
        penalty = self.kappa * np.maximum(diagonal, eps) / np.maximum(1.0, n_eff)
        power = (covariance + penalty * global_power) / np.maximum(diagonal + penalty, eps)
        return np.where(diagonal > eps, power.clip(0, 1), global_power).astype(np.float32)

    def fit_fold(self, documents, target_fold, rel_freqs, audit_probabilities=None, teacher_views=None):
        """Return target-fold posteriors and hierarchical weights from source audits."""
        documents = sorted(documents, key=lambda doc: doc["doc_id"])
        targets = [doc for doc in documents if doc["fold"] == target_fold]
        source_folds = sorted({doc["fold"] for doc in documents if doc["fold"] != target_fold})
        if not targets:
            raise ValueError(f"No documents in target fold {target_fold}")
        if teacher_views is not None and not source_folds:
            raise ValueError("Nested teacher views require at least one source fold")

        def teacher(doc, source_fold):
            if teacher_views is None:
                return doc
            return teacher_views[frozenset((target_fold, source_fold))][doc["doc_id"]]

        def features(doc, view):
            return extract_pair_features(doc["pair_meta"], view["teacher_logits"],
                                         doc["orig_labels"], rel_freqs, view.get("pair_emb"))

        example = teacher(targets[0], source_folds[0] if source_folds else None)
        n_rel = _array(example["teacher_logits"]).shape[-1] - 1
        total_pairs = sum(len(doc["orig_labels"]) for doc in documents)
        rng = np.random.default_rng(self.seed)
        directions = None
        if self.variance_mode == "gradient":
            values = np.random.default_rng(self.seed).choice([-1.0, 1.0], (4, n_rel + 1))
            directions = torch.as_tensor(values / 2, dtype=torch.float32)

        rows_by_fold = {}
        audit_docs = []
        for doc in documents:
            fold = doc["fold"]
            if fold == target_fold:
                continue
            pi = (doc.get("pi") if audit_probabilities is None
                  else audit_probabilities.get(doc["doc_id"]))
            if pi is None:
                continue
            if not 0 < pi <= 1:
                raise ValueError("Audit probabilities must lie in (0, 1]")
            revised = _relation_array(doc["rev_labels"], n_rel).astype(bool)
            if revised.shape != (len(doc["orig_labels"]), n_rel):
                raise ValueError("Revised labels must align with the original candidate pairs")
            if not revised.size:
                audit_docs.append((doc, None, revised, pi))
                continue
            view = teacher(doc, fold)
            x = features(doc, view)
            if x.shape[:2] != revised.shape:
                raise ValueError("Revised labels must align with the source teacher's candidate pairs")
            rows_by_fold.setdefault(fold, []).append(self._training_rows(x, revised, pi, rng))
            audit_docs.append((doc, view, revised, pi))

        with threadpool_limits(limits=1, user_api="blas"):
            all_rows = [row for rows in rows_by_fold.values() for row in rows]
            branches = self._fit_branches(all_rows, n_rel)
            nested = {
                fold: self._fit_branches(
                    [row for other, rows in rows_by_fold.items() if other != fold for row in rows],
                    n_rel,
                )
                for fold in rows_by_fold
            }
            moments = []
            for doc, view, revised, pi in audit_docs:
                fold = doc["fold"]
                stratum = doc.get("audit_stratum", fold)
                if not revised.size:
                    # A zero-weight document still contributes to the sample covariance.
                    dimension = 1 if directions is None else len(directions)
                    moments.append((np.zeros(dimension), np.zeros((dimension, n_rel)), pi, stratum))
                    continue
                imputed = self._predict(nested[fold], features(doc, view))
                hard, soft = self._moments(view["teacher_logits"], imputed, revised, directions)
                weight = len(documents) * len(revised) / total_pairs
                moments.append((hard * weight, soft * weight, pi, stratum))

            result = {}
            for doc in targets:
                views = ([teacher(doc, fold) for fold in source_folds] if teacher_views is not None
                         else [doc])
                predictions = [self._predict(branches, features(doc, view)) for view in views]
                result[doc["doc_id"]] = np.mean(predictions, axis=0, dtype=np.float32)
            return result, self._power(moments, n_rel)
