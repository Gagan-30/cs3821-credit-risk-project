import math
import operator
from typing import Any, Dict, List, Optional, Tuple
from .classifier import Classifier
from .dataset import Dataset
from .instance import Instance

_ITEMGETTER_0 = operator.itemgetter(0)


class TreeNode:
    """Represents an internal decision node or leaf node within a DecisionTree."""

    __slots__ = (
        "is_leaf",
        "prediction",
        "probabilities",
        "feature_idx",
        "threshold",
        "left",
        "right",
    )

    def __init__(
        self,
        is_leaf: bool = False,
        prediction: Optional[Any] = None,
        probabilities: Optional[List[float]] = None,
        feature_idx: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["TreeNode"] = None,
        right: Optional["TreeNode"] = None,
    ):
        self.is_leaf: bool = is_leaf
        self.prediction: Optional[Any] = prediction
        self.probabilities: List[float] = probabilities if probabilities is not None else []
        self.feature_idx: Optional[int] = feature_idx
        self.threshold: Optional[float] = threshold
        self.left: Optional[TreeNode] = left
        self.right: Optional[TreeNode] = right


class DecisionTreeClassifier(Classifier):
    """
    Optimized pure-Python recursive Decision Tree Classifier supporting continuous features,
    Information Gain (Shannon Entropy), Gini Impurity heuristics, and Laplace probability
    smoothing via O(N log N) sorted feature scans and running class-count updates.
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 1e-7,
        laplace_smoothing: float = 0.0,
    ):
        super().__init__()
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'.")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be at least 1 or None.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")
        if laplace_smoothing < 0.0:
            raise ValueError("laplace_smoothing must be non-negative.")

        self.criterion: str = criterion
        self.max_depth: Optional[int] = max_depth
        self.min_samples_split: int = min_samples_split
        self.min_samples_leaf: int = min_samples_leaf
        self.min_impurity_decrease: float = min_impurity_decrease
        self.laplace_smoothing: float = float(laplace_smoothing)
        self.root: Optional[TreeNode] = None
        self.classes: List[Any] = []
        self.n_features_: int = 0
        self._class_to_idx: Dict[Any, int] = {}

    def fit(self, train_data: Dataset) -> None:
        """Constructs the recursive decision tree from the provided training dataset."""
        if len(train_data) == 0:
            raise ValueError("Cannot fit on an empty Dataset.")

        self.n_features_ = train_data.num_features
        self.classes = sorted(set(train_data.get_labels()))
        self._class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        class_to_idx = self._class_to_idx
        records = [(tuple(inst.features), class_to_idx[inst.label]) for inst in train_data.instances]
        self.root = self._build_tree(records, depth=0)
        self.is_fitted = True

    def _smoothed_probabilities(self, counts: List[int], total: int) -> List[float]:
        """Computes Laplace-smoothed class probabilities (c + alpha) / (N + alpha * K)."""
        n_classes = len(self.classes)
        if total <= 0:
            return [1.0 / n_classes] * n_classes
        alpha = self.laplace_smoothing
        denom = total + alpha * n_classes
        return [(c + alpha) / denom for c in counts]

    def _impurity_from_counts(self, counts: List[int], total: int) -> float:
        """Calculates node impurity from integer class counts in O(K)."""
        if total <= 0:
            return 0.0
        inv_total = 1.0 / total
        if self.criterion == "entropy":
            log2_fn = math.log2
            entropy = 0.0
            for c in counts:
                if c > 0:
                    p = c * inv_total
                    entropy -= p * log2_fn(p)
            return entropy
        gini = 1.0
        for c in counts:
            if c > 0:
                p = c * inv_total
                gini -= p * p
        return gini

    def _calc_impurity(self, instances: List[Instance]) -> float:
        """Calculates node impurity using Gini Index or Shannon Entropy."""
        n = len(instances)
        if n == 0:
            return 0.0
        if self._class_to_idx:
            counts = [0] * len(self.classes)
            idx_map = self._class_to_idx
            for inst in instances:
                counts[idx_map[inst.label]] += 1
            return self._impurity_from_counts(counts, n)
        classes = sorted(set(inst.label for inst in instances))
        idx_map = {c: i for i, c in enumerate(classes)}
        counts = [0] * len(classes)
        for inst in instances:
            counts[idx_map[inst.label]] += 1
        return self._impurity_from_counts(counts, n)

    def _calc_probabilities(self, instances: List[Instance]) -> List[float]:
        """Calculates Laplace-smoothed class probability distribution for a subset of instances."""
        n = len(instances)
        n_classes = len(self.classes)
        if n == 0:
            return [1.0 / n_classes] * n_classes
        counts = [0] * n_classes
        idx_map = self._class_to_idx
        for inst in instances:
            counts[idx_map[inst.label]] += 1
        return self._smoothed_probabilities(counts, n)

    def _get_majority_label(self, instances: List[Instance]) -> Any:
        """Determines majority label with deterministic fallback ordering."""
        counts = [0] * len(self.classes)
        idx_map = self._class_to_idx
        for inst in instances:
            counts[idx_map[inst.label]] += 1
        best_idx = max(range(len(counts)), key=lambda i: (counts[i], -i))
        return self.classes[best_idx]

    def _build_tree(self, records: List[Tuple[Tuple[float, ...], int]], depth: int) -> TreeNode:
        """Recursively splits data via O(N log N) sorted feature scans and running class counts."""
        num_samples = len(records)
        n_classes = len(self.classes)

        class_counts = [0] * n_classes
        for _, cls_idx in records:
            class_counts[cls_idx] += 1

        inv_n = 1.0 / num_samples
        probs = self._smoothed_probabilities(class_counts, num_samples)
        best_cls_idx = 0
        best_cls_count = class_counts[0]
        for idx in range(1, n_classes):
            if class_counts[idx] > best_cls_count:
                best_cls_count = class_counts[idx]
                best_cls_idx = idx
        maj_label = self.classes[best_cls_idx]

        current_impurity = self._impurity_from_counts(class_counts, num_samples)
        if (
            current_impurity == 0.0
            or num_samples < self.min_samples_split
            or num_samples < 2 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return TreeNode(is_leaf=True, prediction=maj_label, probabilities=probs)

        num_features = len(records[0][0])
        best_gain = 0.0
        best_feature: Optional[int] = None
        best_threshold: Optional[float] = None
        is_entropy = self.criterion == "entropy"
        log2_fn = math.log2
        last_idx = num_samples - 1
        min_leaf = self.min_samples_leaf

        for feat_idx in range(num_features):
            paired = [(feats[feat_idx], cls_idx) for feats, cls_idx in records]
            paired.sort(key=_ITEMGETTER_0)

            if paired[0][0] == paired[last_idx][0]:
                continue

            left_counts = [0] * n_classes
            right_counts = list(class_counts)
            n_left = 0
            n_right = num_samples

            for i in range(last_idx):
                val_i, cls_i = paired[i]
                left_counts[cls_i] += 1
                right_counts[cls_i] -= 1
                n_left += 1
                n_right -= 1

                if n_left < min_leaf or n_right < min_leaf:
                    continue

                val_next = paired[i + 1][0]
                if val_i == val_next:
                    continue

                inv_left = 1.0 / n_left
                inv_right = 1.0 / n_right

                if is_entropy:
                    left_imp = 0.0
                    for c in left_counts:
                        if c > 0:
                            p = c * inv_left
                            left_imp -= p * log2_fn(p)
                    right_imp = 0.0
                    for c in right_counts:
                        if c > 0:
                            p = c * inv_right
                            right_imp -= p * log2_fn(p)
                else:
                    left_imp = 1.0
                    for c in left_counts:
                        if c > 0:
                            p = c * inv_left
                            left_imp -= p * p
                    right_imp = 1.0
                    for c in right_counts:
                        if c > 0:
                            p = c * inv_right
                            right_imp -= p * p

                split_impurity = (n_left * inv_n) * left_imp + (n_right * inv_n) * right_imp
                gain = current_impurity - split_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat_idx
                    best_threshold = (val_i + val_next) * 0.5

        if best_gain < self.min_impurity_decrease or best_feature is None or best_threshold is None:
            return TreeNode(is_leaf=True, prediction=maj_label, probabilities=probs)

        bf = best_feature
        bt = best_threshold
        best_left: List[Tuple[Tuple[float, ...], int]] = []
        best_right: List[Tuple[Tuple[float, ...], int]] = []
        append_left = best_left.append
        append_right = best_right.append
        for rec in records:
            if rec[0][bf] <= bt:
                append_left(rec)
            else:
                append_right(rec)

        left_child = self._build_tree(best_left, depth + 1)
        right_child = self._build_tree(best_right, depth + 1)

        return TreeNode(
            is_leaf=False,
            prediction=maj_label,
            probabilities=probs,
            feature_idx=bf,
            threshold=bt,
            left=left_child,
            right=right_child,
        )

    def _validate_query(self, features: List[float]) -> None:
        if len(features) != self.n_features_:
            raise ValueError(
                f"Feature count mismatch: fitted on {self.n_features_} features, got {len(features)}."
            )

    def _traverse(self, node: TreeNode, instance: Instance) -> TreeNode:
        """Iteratively traverses the tree to locate the leaf node for an Instance."""
        feats = instance.features
        self._validate_query(feats)
        curr = node
        while not curr.is_leaf:
            curr = curr.left if feats[curr.feature_idx] <= curr.threshold else curr.right
        return curr

    def predict_instance(self, instance: Instance) -> Any:
        """Predicts class label for a single query Instance."""
        if not self.is_fitted or self.root is None:
            raise RuntimeError("Classifier must be fitted before calling predict_instance().")
        return self._traverse(self.root, instance).prediction

    def predict_proba_instance(self, instance: Instance) -> List[float]:
        """Returns class probability distribution for a single query Instance."""
        if not self.is_fitted or self.root is None:
            raise RuntimeError("Classifier must be fitted before calling predict_proba_instance().")
        return self._traverse(self.root, instance).probabilities

    def predict(self, test_data: Dataset) -> List[Any]:
        """Batch-predicts class labels for all instances in test_data."""
        if not self.is_fitted or self.root is None:
            raise RuntimeError("Classifier must be fitted before calling predict().")
        root = self.root
        n_feats = self.n_features_
        preds: List[Any] = []
        append = preds.append
        for inst in test_data.instances:
            feats = inst.features
            if len(feats) != n_feats:
                raise ValueError(
                    f"Feature count mismatch: fitted on {n_feats} features, got {len(feats)}."
                )
            curr = root
            while not curr.is_leaf:
                curr = curr.left if feats[curr.feature_idx] <= curr.threshold else curr.right
            append(curr.prediction)
        return preds

    def predict_proba(self, test_data: Dataset) -> List[List[float]]:
        """Batch-predicts class probability distributions for all instances in test_data."""
        if not self.is_fitted or self.root is None:
            raise RuntimeError("Classifier must be fitted before calling predict_proba().")
        root = self.root
        n_feats = self.n_features_
        probas: List[List[float]] = []
        append = probas.append
        for inst in test_data.instances:
            feats = inst.features
            if len(feats) != n_feats:
                raise ValueError(
                    f"Feature count mismatch: fitted on {n_feats} features, got {len(feats)}."
                )
            curr = root
            while not curr.is_leaf:
                curr = curr.left if feats[curr.feature_idx] <= curr.threshold else curr.right
            append(curr.probabilities)
        return probas

    def predict_and_proba(self, test_data: Dataset) -> Tuple[List[Any], List[List[float]]]:
        """Computes both predictions and class probabilities in a single tree traversal pass."""
        if not self.is_fitted or self.root is None:
            raise RuntimeError("Classifier must be fitted before calling predict_and_proba().")
        root = self.root
        n_feats = self.n_features_
        preds: List[Any] = []
        probas: List[List[float]] = []
        append_pred = preds.append
        append_prob = probas.append
        for inst in test_data.instances:
            feats = inst.features
            if len(feats) != n_feats:
                raise ValueError(
                    f"Feature count mismatch: fitted on {n_feats} features, got {len(feats)}."
                )
            curr = root
            while not curr.is_leaf:
                curr = curr.left if feats[curr.feature_idx] <= curr.threshold else curr.right
            append_pred(curr.prediction)
            append_prob(curr.probabilities)
        return preds, probas