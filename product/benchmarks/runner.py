import statistics
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..classifier import Classifier
from ..dataset import Dataset
from ..decision_tree import DecisionTreeClassifier, TreeNode
from ..instance import Instance
from ..knn import KNNClassifier
from .exporter import ResultExporter
from .metrics import ClassificationMetrics
from .model_spec import ModelSpec
from .model_suite import build_default_model_suite
from .splitter import StratifiedKFold
from .threshold_tuner import ThresholdTuner


@dataclass
class _CountNode:
    """Lightweight mirror of a fitted TreeNode storing exact class counts for fast Laplace relabeling."""

    is_leaf: bool
    prediction: Any
    counts: List[int]
    total: int
    feature_idx: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["_CountNode"] = None
    right: Optional["_CountNode"] = None


@dataclass
class _SplitExecutionCache:
    """Per-fold artifact cache shared across equivalent preprocessing, neighbor search, and tree fits."""

    preprocessed: Dict[str, Tuple[Dataset, Dataset]] = field(default_factory=dict)
    knn_neighbors: Dict[Tuple[str, str], List[List[Tuple[float, Any]]]] = field(default_factory=dict)
    dt_count_trees: Dict[Tuple[Any, ...], Tuple[_CountNode, List[Any], int]] = field(default_factory=dict)
    dt_val_leaf_counts: Dict[Tuple[Any, ...], List[Tuple[List[int], int]]] = field(default_factory=dict)


@dataclass
class _SuiteExecutionPlan:
    """Suite-wide metadata and fold caches enabling zero-redundancy evaluation across ModelSpecs."""

    max_k_by_scaler_metric: Dict[Tuple[str, str], int] = field(default_factory=dict)
    outer_caches: Dict[int, _SplitExecutionCache] = field(default_factory=dict)
    inner_fold_splits: Dict[int, List[Tuple[Dataset, Dataset]]] = field(default_factory=dict)
    inner_caches: Dict[Tuple[int, int], _SplitExecutionCache] = field(default_factory=dict)
    oof_threshold_cache: Dict[Tuple[int, Tuple[Any, ...]], float] = field(default_factory=dict)
    peak_kb_cache: Dict[str, float] = field(default_factory=dict)


def _dt_structure_key(scaler: str, dt: DecisionTreeClassifier) -> Tuple[Any, ...]:
    """Canonical key identifying tree split structure independent of laplace_smoothing."""
    return (
        scaler,
        dt.criterion,
        dt.max_depth,
        dt.min_samples_split,
        dt.min_samples_leaf,
        dt.min_impurity_decrease,
    )


def _build_count_tree(
    node: TreeNode,
    instances: List[Instance],
    class_to_idx: Dict[Any, int],
    n_classes: int,
) -> _CountNode:
    """Records exact class counts at every node of an already-fitted DecisionTree."""
    counts = [0] * n_classes
    for inst in instances:
        counts[class_to_idx[inst.label]] += 1
    total = len(instances)

    if node.is_leaf or node.left is None or node.right is None:
        return _CountNode(
            is_leaf=True,
            prediction=node.prediction,
            counts=counts,
            total=total,
        )

    feat_idx = node.feature_idx
    thresh = node.threshold
    left_insts = [inst for inst in instances if inst.features[feat_idx] <= thresh]  # type: ignore[index, operator]
    right_insts = [inst for inst in instances if inst.features[feat_idx] > thresh]  # type: ignore[index, operator]

    return _CountNode(
        is_leaf=False,
        prediction=node.prediction,
        counts=counts,
        total=total,
        feature_idx=feat_idx,
        threshold=thresh,
        left=_build_count_tree(node.left, left_insts, class_to_idx, n_classes),
        right=_build_count_tree(node.right, right_insts, class_to_idx, n_classes),
    )


def _clone_tree_with_laplace(count_node: _CountNode, alpha: float, n_classes: int) -> TreeNode:
    """Materializes a TreeNode hierarchy with updated Laplace-smoothed leaf probabilities."""
    total = count_node.total
    if total == 0:
        probs = [1.0 / n_classes] * n_classes
    else:
        denom = total + alpha * n_classes
        probs = [(c + alpha) / denom for c in count_node.counts]

    if count_node.is_leaf or count_node.left is None or count_node.right is None:
        return TreeNode(is_leaf=True, prediction=count_node.prediction, probabilities=probs)

    return TreeNode(
        is_leaf=False,
        prediction=count_node.prediction,
        probabilities=probs,
        feature_idx=count_node.feature_idx,
        threshold=count_node.threshold,
        left=_clone_tree_with_laplace(count_node.left, alpha, n_classes),
        right=_clone_tree_with_laplace(count_node.right, alpha, n_classes),
    )


def _traverse_count_leaf(root: _CountNode, instance: Instance, n_features: int) -> Tuple[List[int], int]:
    """Traverses a _CountNode tree to return the leaf's (counts, total) for an instance."""
    if len(instance.features) != n_features:
        raise ValueError(
            f"Feature count mismatch: fitted on {n_features} features, got {len(instance.features)}."
        )
    curr = root
    feats = instance.features
    while not curr.is_leaf:
        val = feats[curr.feature_idx]  # type: ignore[index]
        if val <= curr.threshold:  # type: ignore[operator]
            curr = curr.left  # type: ignore[assignment]
        else:
            curr = curr.right  # type: ignore[assignment]
    return curr.counts, curr.total


class BenchmarkRunner:
    """
    Standalone empirical benchmark and metric evaluation engine for credit risk classifiers.
    Enforces strict train-fold-only preprocessing encapsulation, stratified K-fold validation,
    leakage-free OOF threshold tuning on predict_proba, asymmetric cost-loss analysis,
    ROC-AUC scoring, latency/memory profiling, and CSV/JSON export.
    """

    def __init__(
        self,
        dataset: Dataset,
        dataset_name: str,
        n_splits: int = 5,
        seed: int = 42,
        cost_fp: float = 1.0,
        cost_fn: float = 5.0,
        positive_label: Any = 1,
        negative_label: Any = 0,
        tune_thresholds: bool = True,
        inner_splits: int = 5,
    ):
        self.dataset: Dataset = dataset
        self.dataset_name: str = dataset_name
        self.n_splits: int = n_splits
        self.seed: int = seed
        self.cost_fp: float = cost_fp
        self.cost_fn: float = cost_fn
        self.positive_label: Any = positive_label
        self.negative_label: Any = negative_label
        self.tune_thresholds: bool = tune_thresholds
        self.inner_splits: int = inner_splits
        self.folds: List[Tuple[Dataset, Dataset]] = StratifiedKFold(
            n_splits=n_splits, shuffle=True, seed=seed
        ).split(dataset)
        self.tuner: ThresholdTuner = ThresholdTuner(
            cost_fp=cost_fp,
            cost_fn=cost_fn,
            positive_label=positive_label,
            negative_label=negative_label,
            inner_splits=inner_splits,
            seed=seed,
        )
