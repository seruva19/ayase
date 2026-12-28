"""Probe frozen video embeddings for recoverable physical information.

Samples supply an embedding and a scalar physical target, retrieval labels,
or both. This WEB adaptation evaluates the caller's dataset, with R² and
RMSE on out-of-fold predictions and cosine nDCG on explicit relevance IDs.
"""

import json
import logging
from pathlib import Path

import numpy as np

from ayase.base_modules import BatchMetricModule

logger = logging.getLogger(__name__)


def _vector(value):
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if vector.ndim == 1 and vector.size and np.isfinite(vector).all():
        return vector
    return None


def _ridge_predict(x, y, test, alpha):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=alpha).fit(scaler.transform(x), y)
    return model.predict(scaler.transform(test))


def _nested_probe(x, y, folds, inner_folds, alphas, seed):
    from sklearn.model_selection import KFold

    if len(y) < 4 or np.ptp(y) == 0:
        return None
    alphas = tuple(float(alpha) for alpha in alphas)
    if not alphas or any(not np.isfinite(alpha) or alpha <= 0 for alpha in alphas):
        raise ValueError("WEB regularization candidates must be finite and positive")
    outer = KFold(n_splits=min(int(folds), len(y)), shuffle=True, random_state=seed)
    predicted = np.empty_like(y)
    for index, (train, test) in enumerate(outer.split(x)):
        inner = KFold(
            n_splits=min(int(inner_folds), len(train)), shuffle=True, random_state=seed + index + 10_000
        )
        splits = list(inner.split(train))
        errors = []
        for alpha in alphas:
            fold_errors = []
            for fit, valid in splits:
                fit, valid = train[fit], train[valid]
                estimate = _ridge_predict(x[fit], y[fit], x[valid], alpha)
                scale = max(float(np.ptp(y[fit])), np.finfo(float).eps)
                fold_errors.append(np.mean(np.abs(estimate - y[valid])) / scale)
            errors.append(np.mean(fold_errors))
        predicted[test] = _ridge_predict(x[train], y[train], x[test], alphas[int(np.argmin(errors))])
    residual = float(np.sum((y - predicted) ** 2))
    return 1.0 - residual / float(np.sum((y - y.mean()) ** 2)), float(np.sqrt(residual / len(y)))


def _retrieval_ndcg(records, k):
    if k < 1:
        raise ValueError("WEB retrieval_k must be positive")
    usable = [(key, feature, query, relevant) for key, feature, _, query, relevant in records
              if np.linalg.norm(feature) > 0]
    if not usable:
        return None
    ids = [row[0] for row in usable]
    embeddings = np.stack([row[1] for row in usable])
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    scores = []
    for index, (key, feature, query, relevant) in enumerate(usable):
        if not relevant:
            continue
        same_space = query is None
        query = feature if same_space else query
        if query.shape != feature.shape or np.linalg.norm(query) <= 0:
            continue
        positive = relevant.intersection(ids)
        if same_space:
            positive.discard(key)
        if not positive:
            continue
        cosine = embeddings @ (query / np.linalg.norm(query))
        if same_space:
            cosine[index] = -np.inf
        count = min(k, len(ids) - int(same_space))
        order = np.argsort(-cosine, kind="stable")[:count]
        discounts = 1.0 / np.log2(np.arange(2, count + 2))
        dcg = sum(discounts[rank] for rank, match in enumerate(order) if ids[match] in positive)
        scores.append(float(dcg / discounts[:len(positive)].sum()))
    return float(np.mean(scores)) if scores else None


class WorldEmbeddingBenchModule(BatchMetricModule):
    name = "world_embedding_bench"
    description = "Nested physical regression and retrieval from frozen video embeddings"
    input_type = "batch"
    implementation_status = "approximate"
    provenance = "adapted"
    sources = {"*": "World Embedding Benchmark, https://arxiv.org/abs/2610.03632"}
    implementation_notes = 'Nested physical regression and retrieval from frozen video embeddings.'
    implementation_review = 'Source inspection; confidence medium; pretrained inference not validated.'
    deviations = {"*": "Caller-supplied single target and embedding space; no canonical dataset splits."}
    models = []
    default_config = {
        "annotations": None,
        "outer_folds": 5,
        "inner_folds": 4,
        "alphas": [0.0001, 0.01, 1.0, 100.0],
        "retrieval_k": 10,
        "seed": 42,
    }
    metric_info = {
        "web_physics_r2": "Out-of-fold physical regression R²",
        "web_physics_rmse": "Out-of-fold physical regression RMSE in target units",
        "web_retrieval_ndcg": "Mean cosine retrieval nDCG at configured k",
    }
    metric_groups = dict.fromkeys(metric_info, "dataset")

    def __init__(self, config=None):
        super().__init__(config)
        self._published = False

    def on_execute(self):
        self.reset_cohort()

    def reset_cohort(self) -> None:
        super().reset_cohort()
        self._published = False

    def extract_reference_features(self, sample):
        return None

    def extract_features(self, sample):
        """Read config annotations, sample.metadata['web'], or <stem>.web.json."""
        if not sample.is_video:
            return None
        try:
            path = Path(sample.path)
            annotations = self.config["annotations"] or {}
            record = annotations.get(str(path), sample.metadata.get("web"))
            if record is None:
                sidecar = path.with_suffix(".web.json")
                record = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
            feature = _vector(record.get("embedding", sample.embedding))
            if feature is None:
                return None
            target = record.get("target")
            if type(target) not in (int, float) or not np.isfinite(target):
                target = None
            raw_query = record.get("query_embedding")
            query = _vector(raw_query)
            relevant = record.get("relevant_ids", [])
            relevant = set(relevant) if isinstance(relevant, list) and all(
                isinstance(value, str) for value in relevant
            ) and (raw_query is None or query is not None) else set()
            return str(record.get("id", path)), feature, target, query, relevant
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("WEB skipped invalid annotation for %s: %s", sample.path, exc)
            return None

    def _metrics(self, features):
        if not features:
            return {}
        ids = [row[0] for row in features]
        if len(set(ids)) != len(ids) or len({row[1].size for row in features}) != 1:
            raise ValueError("WEB requires unique sample IDs and a common embedding dimension")
        scores = {}
        usable = [(feature, target) for _, feature, target, _, _ in features if target is not None]
        if usable:
            vectors, targets = zip(*usable)
            probe = _nested_probe(
                np.stack(vectors), np.asarray(targets, dtype=float), self.config["outer_folds"],
                self.config["inner_folds"], self.config["alphas"], self.config["seed"],
            )
            if probe is not None:
                scores["web_physics_r2"], scores["web_physics_rmse"] = probe
        retrieval = _retrieval_ndcg(features, int(self.config["retrieval_k"]))
        if retrieval is not None:
            scores["web_retrieval_ndcg"] = retrieval
        return scores

    def compute_distribution_metric(self, features, reference_features=None):
        return self._metrics(features).get("web_physics_r2")

    def post_process(self, all_samples):
        if self._published:
            return
        self._published = True
        try:
            scores = self._metrics(self._feature_cache)
            if self.pipeline is not None:
                for name, value in scores.items():
                    self.pipeline.add_dataset_metric(name, value)
        except (ValueError, TypeError, ImportError) as exc:
            logger.warning("WEB evaluation skipped: %s", exc)

    def on_dispose(self):
        self._feature_cache.clear()
        self._reference_cache.clear()
        super().on_dispose()
