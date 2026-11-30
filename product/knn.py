import heapq
import math
import operator
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .classifier import Classifier
from .dataset import Dataset
from .instance import Instance

_ITEMGETTER_0 = operator.itemgetter(0)


class KNNClassifier(Classifier):
    """
    Optimized pure-Python k-Nearest Neighbours classifier supporting Euclidean/Manhattan
    metrics, four tie-breaking policies (majority, distance_weighted, neighbor_reduction,
    class_prior), and optional probability-threshold classification.
    """

    def __init__(
        self,
        k: int = 3,
        metric: str = "euclidean",
        tie_breaker: str = "majority",
        threshold: Optional[float] = None,
        positive_label: Any = 1,
    ):
        super().__init__()
        if k < 1:
            raise ValueError("k must be a positive integer.")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be 'euclidean' or 'manhattan'.")
        if tie_breaker not in ("majority", "distance_weighted", "neighbor_reduction", "class_prior"):
            raise ValueError(
                "tie_breaker must be 'majority', 'distance_weighted', 'neighbor_reduction', or 'class_prior'."
            )
        if threshold is not None and not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be between 0.0 and 1.0 when provided.")

        self.k: int = k
        self.metric: str = metric
        self.tie_breaker: str = tie_breaker
        self.threshold: Optional[float] = threshold
        self.positive_label: Any = positive_label

        self.train_data: Dataset = Dataset()
        self.classes: List[Any] = []
        self.class_priors: Dict[Any, int] = {}
        self._class_to_idx: Dict[Any, int] = {}
        self._train_features: List[Tuple[float, ...]] = []
        self._train_labels: List[Any] = []

    def fit(self, train_data: Dataset) -> None:
        """Caches training feature tuples/labels, unique classes, and class priors."""
        if len(train_data) == 0:
            raise ValueError("Cannot fit on an empty Dataset.")

        self.train_data = train_data
        self._train_features = [tuple(inst.features) for inst in train_data]
        self._train_labels = [inst.label for inst in train_data]
        self.classes = sorted(set(self._train_labels))
        self._class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.class_priors = dict(Counter(self._train_labels))
        self.is_fitted = True

    def _calc_distance(self, inst1: Instance, inst2: Instance) -> float:
        """Calculates L1 (Manhattan) or L2 (Euclidean) distance between two instances."""
        if self.metric == "euclidean":
            return math.dist(inst1.features, inst2.features)
        return sum(map(abs, map(operator.sub, inst1.features, inst2.features)))

    def _get_k_neighbors_raw(self, query_feats: Tuple[float, ...]) -> List[Tuple[float, Any]]:
        """Returns top k (distance, label) pairs using C-backed distance kernels and heap selection."""
        if self.metric == "euclidean":
            dist_fn = math.dist
            pairs = ((dist_fn(query_feats, tf), lbl) for tf, lbl in zip(self._train_features, self._train_labels))
        else:
            sub_fn = operator.sub
            abs_fn = abs
            pairs = (
                (sum(map(abs_fn, map(sub_fn, query_feats, tf))), lbl)
                for tf, lbl in zip(self._train_features, self._train_labels)
            )

        if self.k == 1:
            return [min(pairs, key=_ITEMGETTER_0)]
        return heapq.nsmallest(self.k, pairs, key=_ITEMGETTER_0)

    def _break_tie_class_prior(self, tied_classes: List[Any]) -> Any:
        """Resolves ties deterministically by highest training class prior, then class order."""
        priors = self.class_priors
        idx_map = self._class_to_idx
        return max(tied_classes, key=lambda c: (priors.get(c, 0), -idx_map[c]))

    def _proba_from_neighbors(self, neighbors: List[Tuple[float, Any]]) -> List[float]:
        """Computes class probability vector from a query's k nearest neighbors."""
        n_classes = len(self.classes)
        if self.tie_breaker == "distance_weighted":
            weights = [0.0] * n_classes
            idx_map = self._class_to_idx
            for dist, lbl in neighbors:
                weights[idx_map[lbl]] += 1.0 / (dist + 1e-9)
            total_w = sum(weights)
            if total_w <= 0.0:
                return [1.0 / n_classes] * n_classes
            return [w / total_w for w in weights]

        counts = [0] * n_classes
        idx_map = self._class_to_idx
        for _, lbl in neighbors:
            counts[idx_map[lbl]] += 1
        inv_k = 1.0 / len(neighbors)
        return [c * inv_k for c in counts]

    def _label_from_neighbors(self, neighbors: List[Tuple[float, Any]], probas: Optional[List[float]] = None) -> Any:
        """Resolves predicted label from k nearest neighbors (or probability threshold if configured)."""
        if self.threshold is not None and self.positive_label in self._class_to_idx and len(self.classes) == 2:
            probs = probas if probas is not None else self._proba_from_neighbors(neighbors)
            pos_idx = self._class_to_idx[self.positive_label]
            neg_label = self.classes[1 - pos_idx]
            return self.positive_label if probs[pos_idx] >= self.threshold else neg_label

        if self.tie_breaker == "distance_weighted":
            probs = probas if probas is not None else self._proba_from_neighbors(neighbors)
            max_w = max(probs)
            tied = [cls for cls, w in zip(self.classes, probs) if math.isclose(w, max_w, rel_tol=1e-7)]
            return tied[0] if len(tied) == 1 else self._break_tie_class_prior(tied)

        if self.tie_breaker == "neighbor_reduction":
            end = len(neighbors)
            while end > 0:
                votes = Counter(neighbors[i][1] for i in range(end))
                max_votes = max(votes.values())
                top_classes = [cls for cls, count in votes.items() if count == max_votes]
                if len(top_classes) == 1:
                    return top_classes[0]
                if end == 1:
                    return self._break_tie_class_prior(top_classes)
                end -= 1
            return self._break_tie_class_prior(self.classes)

        votes = Counter(lbl for _, lbl in neighbors)
        max_votes = max(votes.values())
        top_classes = [cls for cls, count in votes.items() if count == max_votes]
        return top_classes[0] if len(top_classes) == 1 else self._break_tie_class_prior(top_classes)

    def predict_instance(self, instance: Instance) -> Any:
        """Predicts class label for a single query Instance."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_instance().")
        neighbors = self._get_k_neighbors_raw(tuple(instance.features))
        return self._label_from_neighbors(neighbors)

    def predict_proba_instance(self, instance: Instance) -> List[float]:
        """Returns class probability distribution for a single query Instance."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_proba_instance().")
        neighbors = self._get_k_neighbors_raw(tuple(instance.features))
        return self._proba_from_neighbors(neighbors)

    def predict(self, test_data: Dataset) -> List[Any]:
        """Batch-predicts target labels for all instances in test_data."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict().")
        get_nb = self._get_k_neighbors_raw
        to_lbl = self._label_from_neighbors
        return [to_lbl(get_nb(tuple(inst.features))) for inst in test_data]

    def predict_proba(self, test_data: Dataset) -> List[List[float]]:
        """Batch-predicts class probabilities for all instances in test_data."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_proba().")
        get_nb = self._get_k_neighbors_raw
        to_prob = self._proba_from_neighbors
        return [to_prob(get_nb(tuple(inst.features))) for inst in test_data]

    def predict_and_proba(self, test_data: Dataset) -> Tuple[List[Any], List[List[float]]]:
        """Computes both predictions and class probabilities in a single neighbor search pass."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_and_proba().")
        preds: List[Any] = []
        probas: List[List[float]] = []
        get_nb = self._get_k_neighbors_raw
        to_prob = self._proba_from_neighbors
        to_lbl = self._label_from_neighbors
        for inst in test_data:
            nb = get_nb(tuple(inst.features))
            p = to_prob(nb)
            probas.append(p)
            preds.append(to_lbl(nb, probas=p))
        return preds, probas