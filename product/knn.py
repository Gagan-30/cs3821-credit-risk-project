import heapq
import itertools
import math
import operator
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .classifier import Classifier
from .dataset import Dataset
from .instance import Instance


class KNNClassifier(Classifier):
    """
    Optimized pure-Python k-Nearest Neighbours classifier supporting Euclidean/Manhattan
    metrics, four tie-breaking policies (majority, distance_weighted, neighbor_reduction,
    class_prior), batch neighbor reuse, and optional probability-threshold classification.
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
        self.n_features_: int = 0
        self._class_to_idx: Dict[Any, int] = {}
        self._train_features: List[Tuple[float, ...]] = []
        self._train_labels: List[Any] = []

    def fit(self, train_data: Dataset) -> None:
        """Caches training feature tuples/labels, unique classes, and class priors."""
        if len(train_data) == 0:
            raise ValueError("Cannot fit on an empty Dataset.")

        self.train_data = train_data
        self.n_features_ = train_data.num_features
        self._train_features = [tuple(inst.features) for inst in train_data]
        self._train_labels = [inst.label for inst in train_data]
        self.classes = sorted(set(self._train_labels))
        self._class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.class_priors = dict(Counter(self._train_labels))
        self.is_fitted = True

    def _validate_query(self, features: List[float]) -> Tuple[float, ...]:
        if len(features) != self.n_features_:
            raise ValueError(
                f"Feature count mismatch: fitted on {self.n_features_} features, got {len(features)}."
            )
        return tuple(features)

    def _calc_distance(self, inst1: Instance, inst2: Instance) -> float:
        """Calculates L1 (Manhattan) or L2 (Euclidean) distance between two instances."""
        if len(inst1.features) != len(inst2.features):
            raise ValueError("Instances must have equal feature counts.")
        if self.metric == "euclidean":
            return math.dist(inst1.features, inst2.features)
        return sum(map(abs, map(operator.sub, inst1.features, inst2.features)))

    def _get_k_neighbors_raw(
        self,
        query_feats: Tuple[float, ...],
        n_neighbors: Optional[int] = None,
    ) -> List[Tuple[float, Any]]:
        """
        Returns top k (distance, label) pairs sorted by distance ascending, breaking
        exact distance ties deterministically by training index rather than label value.
        """
        k_target = self.k if n_neighbors is None else n_neighbors
        if k_target < 1:
            raise ValueError("n_neighbors must be a positive integer.")
        effective_k = min(k_target, len(self._train_features))

        if self.metric == "euclidean":
            dist_fn = math.dist
            dists = (dist_fn(query_feats, tf) for tf in self._train_features)
        else:
            sub = operator.sub
            abs_fn = abs
            sum_fn = sum
            map_fn = map
            dists = (
                sum_fn(map_fn(abs_fn, map_fn(sub, query_feats, tf)))
                for tf in self._train_features
            )

        indexed_pairs = zip(dists, itertools.count(), self._train_labels)

        if effective_k == 1:
            best_dist, _, best_lbl = min(indexed_pairs)
            return [(best_dist, best_lbl)]

        top_k = heapq.nsmallest(effective_k, indexed_pairs)
        return [(dist, lbl) for dist, _, lbl in top_k]

    def kneighbors_raw(
        self,
        test_data: Dataset,
        n_neighbors: Optional[int] = None,
    ) -> List[List[Tuple[float, Any]]]:
        """Batch-computes sorted top-k (distance, label) neighbor lists for test_data."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling kneighbors_raw().")
        val_q = self._validate_query
        get_nb = self._get_k_neighbors_raw
        return [get_nb(val_q(inst.features), n_neighbors=n_neighbors) for inst in test_data]

    def _break_tie_class_prior(self, tied_classes: List[Any]) -> Any:
        """Resolves ties deterministically by highest training class prior, then class order."""
        priors = self.class_priors
        idx_map = self._class_to_idx
        return max(tied_classes, key=lambda c: (priors.get(c, 0), -idx_map[c]))

    def _proba_from_neighbors(self, neighbors: Sequence[Tuple[float, Any]]) -> List[float]:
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

    def _label_from_neighbors(
        self,
        neighbors: Sequence[Tuple[float, Any]],
        probas: Optional[List[float]] = None,
    ) -> Any:
        """Resolves predicted label from k nearest neighbors (or probability threshold if configured)."""
        if self.threshold is not None:
            if len(self.classes) == 1:
                only_cls = self.classes[0]
                if only_cls == self.positive_label:
                    return self.positive_label if 1.0 >= self.threshold else only_cls
                return only_cls
            if len(self.classes) != 2 or self.positive_label not in self._class_to_idx:
                raise ValueError(
                    "Probability threshold requires binary classification with positive_label present in training classes."
                )
            probs = probas if probas is not None else self._proba_from_neighbors(neighbors)
            pos_idx = self._class_to_idx[self.positive_label]
            neg_label = self.classes[1 - pos_idx]
            return self.positive_label if probs[pos_idx] >= self.threshold else neg_label

        if self.tie_breaker == "distance_weighted":
            probs = probas if probas is not None else self._proba_from_neighbors(neighbors)
            max_w = max(probs)
            tied = [
                cls for cls, w in zip(self.classes, probs)
                if math.isclose(w, max_w, rel_tol=1e-12, abs_tol=1e-12)
            ]
            return tied[0] if len(tied) == 1 else self._break_tie_class_prior(tied)

        if self.tie_breaker == "neighbor_reduction":
            end = len(neighbors)
            while end > 0:
                votes = Counter(neighbors[i][1] for i in range(end))
                max_votes = max(votes.values())
                top_classes = [cls for cls, count in votes.items() if count == max_votes]
                if len(top_classes) == 1:
                    return top_classes[0]
                # Drop all neighbors tied at the current maximum distance shell
                furthest_dist = neighbors[end - 1][0]
                next_end = end - 1
                while next_end > 0 and math.isclose(
                    neighbors[next_end - 1][0], furthest_dist, rel_tol=1e-12, abs_tol=1e-12
                ):
                    next_end -= 1
                if next_end == 0:
                    return self._break_tie_class_prior(top_classes)
                end = next_end
            return self._break_tie_class_prior(self.classes)

        votes = Counter(lbl for _, lbl in neighbors)
        max_votes = max(votes.values())
        top_classes = [cls for cls, count in votes.items() if count == max_votes]
        return top_classes[0] if len(top_classes) == 1 else self._break_tie_class_prior(top_classes)

    def predict_instance(self, instance: Instance) -> Any:
        """Predicts class label for a single query Instance."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_instance().")
        query_feats = self._validate_query(instance.features)
        neighbors = self._get_k_neighbors_raw(query_feats)
        return self._label_from_neighbors(neighbors)

    def predict_proba_instance(self, instance: Instance) -> List[float]:
        """Returns class probability distribution for a single query Instance."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_proba_instance().")
        query_feats = self._validate_query(instance.features)
        neighbors = self._get_k_neighbors_raw(query_feats)
        return self._proba_from_neighbors(neighbors)

    def predict(self, test_data: Dataset) -> List[Any]:
        """Batch-predicts target labels for all instances in test_data."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict().")
        val_q = self._validate_query
        get_nb = self._get_k_neighbors_raw
        to_lbl = self._label_from_neighbors
        return [to_lbl(get_nb(val_q(inst.features))) for inst in test_data]

    def predict_proba(self, test_data: Dataset) -> List[List[float]]:
        """Batch-predicts class probabilities for all instances in test_data."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_proba().")
        val_q = self._validate_query
        get_nb = self._get_k_neighbors_raw
        to_prob = self._proba_from_neighbors
        return [to_prob(get_nb(val_q(inst.features))) for inst in test_data]

    def predict_and_proba(self, test_data: Dataset) -> Tuple[List[Any], List[List[float]]]:
        """Computes both predictions and class probabilities in a single neighbor search pass."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_and_proba().")
        preds: List[Any] = []
        probas: List[List[float]] = []
        val_q = self._validate_query
        get_nb = self._get_k_neighbors_raw
        to_prob = self._proba_from_neighbors
        to_lbl = self._label_from_neighbors
        for inst in test_data:
            nb = get_nb(val_q(inst.features))
            p = to_prob(nb)
            probas.append(p)
            preds.append(to_lbl(nb, probas=p))
        return preds, probas

    def predict_and_proba_from_neighbors(
        self,
        neighbor_lists: Sequence[Sequence[Tuple[float, Any]]],
    ) -> Tuple[List[Any], List[List[float]]]:
        """
        Computes predictions and class probabilities directly from precomputed sorted
        (distance, label) neighbor lists (slicing to self.k when longer lists are passed).
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_and_proba_from_neighbors().")
        k = self.k
        preds: List[Any] = []
        probas: List[List[float]] = []
        to_prob = self._proba_from_neighbors
        to_lbl = self._label_from_neighbors
        for nb in neighbor_lists:
            sliced = nb[:k] if len(nb) > k else nb
            p = to_prob(sliced)
            probas.append(p)
            preds.append(to_lbl(sliced, probas=p))
        return preds, probas