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

    @staticmethod
    def _build_suite_plan(specs: Sequence[ModelSpec]) -> _SuiteExecutionPlan:
        """Inspects ModelSpecs once to find maximum k per (scaler, metric) for neighbor sharing."""
        plan = _SuiteExecutionPlan()
        for spec in specs:
            probe = spec.builder()
            if isinstance(probe, KNNClassifier):
                key = (spec.scaler, probe.metric)
                prev = plan.max_k_by_scaler_metric.get(key, 0)
                if probe.k > prev:
                    plan.max_k_by_scaler_metric[key] = probe.k
        return plan

    @staticmethod
    def _get_preprocessed_pair(
        spec: ModelSpec,
        train_raw: Dataset,
        val_raw: Dataset,
        split_cache: Optional[_SplitExecutionCache],
    ) -> Tuple[Dataset, Dataset]:
        """Returns (train_ds, val_ds) with train-fold-only preprocessing cached per scaler."""
        if split_cache is not None and spec.scaler in split_cache.preprocessed:
            return split_cache.preprocessed[spec.scaler]

        preprocessor = spec.create_preprocessor()
        if preprocessor is not None:
            train_ds = preprocessor.fit_transform(train_raw)
            val_ds = preprocessor.transform(val_raw)
        else:
            train_ds = train_raw
            val_ds = val_raw

        if split_cache is not None:
            split_cache.preprocessed[spec.scaler] = (train_ds, val_ds)
        return train_ds, val_ds

    @staticmethod
    def _measure_peak_kb_once(
        spec: ModelSpec,
        train_ds: Dataset,
        val_ds: Dataset,
    ) -> float:
        """Measures peak Python heap allocation in KiB without distorting timed latency."""
        if tracemalloc.is_tracing():
            return 0.0
        clf_mem = spec.builder()
        tracemalloc.start()
        try:
            clf_mem.fit(train_ds)
            _, fit_peak = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            if hasattr(clf_mem, "predict_and_proba"):
                clf_mem.predict_and_proba(val_ds)
            else:
                clf_mem.predict(val_ds)
                clf_mem.predict_proba(val_ds)
            _, pred_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return max(fit_peak, pred_peak) / 1024.0

    def _fit_and_predict_cached(
        self,
        spec: ModelSpec,
        train_ds: Dataset,
        val_ds: Dataset,
        split_cache: Optional[_SplitExecutionCache],
        max_k_lookup: Optional[Dict[Tuple[str, str], int]],
    ) -> Tuple[Classifier, List[Any], List[List[float]], float, float]:
        """
        Fits and predicts using split-level caches for k-NN neighbor lists and
        DecisionTree split structures while measuring uninflated wall-clock latency.
        """
        clf = spec.builder()

        # 1. Optimized k-NN path with cross-k / cross-tie-breaker neighbor reuse
        if isinstance(clf, KNNClassifier):
            t_fit_start = time.perf_counter_ns()
            clf.fit(train_ds)
            fit_ms = (time.perf_counter_ns() - t_fit_start) / 1e6

            nb_key = (spec.scaler, clf.metric)
            t_pred_start = time.perf_counter_ns()
            if split_cache is not None and nb_key in split_cache.knn_neighbors:
                cached_neighbors = split_cache.knn_neighbors[nb_key]
                y_pred, probas = clf.predict_and_proba_from_neighbors(cached_neighbors)
            elif split_cache is not None:
                max_k = max_k_lookup.get(nb_key, clf.k) if max_k_lookup else clf.k
                neighbors_all = clf.kneighbors_raw(val_ds, n_neighbors=max_k)
                split_cache.knn_neighbors[nb_key] = neighbors_all
                y_pred, probas = clf.predict_and_proba_from_neighbors(neighbors_all)
            else:
                y_pred, probas = clf.predict_and_proba(val_ds)
            predict_ms = (time.perf_counter_ns() - t_pred_start) / 1e6
            return clf, y_pred, probas, fit_ms, predict_ms

        # 2. Optimized DecisionTree path sharing split structures across Laplace alphas
        if isinstance(clf, DecisionTreeClassifier):
            dt_key = _dt_structure_key(spec.scaler, clf)
            if split_cache is not None and dt_key in split_cache.dt_count_trees:
                count_root, classes, n_features = split_cache.dt_count_trees[dt_key]
                t_fit_start = time.perf_counter_ns()
                clf.n_features_ = n_features
                clf.classes = list(classes)
                clf._class_to_idx = {c: i for i, c in enumerate(clf.classes)}
                clf.root = _clone_tree_with_laplace(count_root, clf.laplace_smoothing, len(clf.classes))
                clf.is_fitted = True
                fit_ms = (time.perf_counter_ns() - t_fit_start) / 1e6
            else:
                t_fit_start = time.perf_counter_ns()
                clf.fit(train_ds)
                fit_ms = (time.perf_counter_ns() - t_fit_start) / 1e6
                if split_cache is not None and clf.root is not None:
                    count_root = _build_count_tree(
                        clf.root,
                        train_ds.instances,
                        clf._class_to_idx,
                        len(clf.classes),
                    )
                    split_cache.dt_count_trees[dt_key] = (
                        count_root,
                        list(clf.classes),
                        clf.n_features_,
                    )

            t_pred_start = time.perf_counter_ns()
            y_pred = clf.predict(val_ds)
            probas = clf.predict_proba(val_ds)
            predict_ms = (time.perf_counter_ns() - t_pred_start) / 1e6
            return clf, y_pred, probas, fit_ms, predict_ms

        # 3. Generic fallback for any custom Classifier implementation
        t_fit_start = time.perf_counter_ns()
        clf.fit(train_ds)
        fit_ms = (time.perf_counter_ns() - t_fit_start) / 1e6

        t_pred_start = time.perf_counter_ns()
        if hasattr(clf, "predict_and_proba"):
            y_pred, probas = clf.predict_and_proba(val_ds)
        else:
            y_pred = clf.predict(val_ds)
            probas = clf.predict_proba(val_ds)
        predict_ms = (time.perf_counter_ns() - t_pred_start) / 1e6
        return clf, y_pred, probas, fit_ms, predict_ms

    def _compute_oof_threshold(
        self,
        spec: ModelSpec,
        fold_idx: int,
        train_raw: Dataset,
        suite_plan: Optional[_SuiteExecutionPlan],
    ) -> float:
        """
        Computes leakage-free inner-CV OOF threshold for spec on train_raw, reusing
        inner-fold preprocessing, neighbor lists, tree structures, and identical OOF score vectors.
        """
        if not self.tune_thresholds:
            return self.tuner.bayes_optimal_threshold

        probe = spec.builder()

        # Fallback to standalone ThresholdTuner if running outside a suite plan or for custom classifiers
        if suite_plan is None or not isinstance(probe, (KNNClassifier, DecisionTreeClassifier)):
            return self.tuner.fit_optimal_threshold(spec, train_raw)

        n_inner = min(self.inner_splits, len(train_raw))
        if n_inner < 2:
            return self.tuner.bayes_optimal_threshold

        # Canonical OOF probability key (models with identical predict_proba share the exact same threshold)
        if isinstance(probe, KNNClassifier):
            oof_key: Tuple[Any, ...] = (
                "knn",
                spec.scaler,
                probe.metric,
                probe.k,
                probe.tie_breaker == "distance_weighted",
            )
        else:
            oof_key = (
                "dt",
                _dt_structure_key(spec.scaler, probe),
                probe.laplace_smoothing,
            )

        cache_lookup_key = (fold_idx, oof_key)
        if cache_lookup_key in suite_plan.oof_threshold_cache:
            return suite_plan.oof_threshold_cache[cache_lookup_key]

        if fold_idx not in suite_plan.inner_fold_splits:
            suite_plan.inner_fold_splits[fold_idx] = StratifiedKFold(
                n_splits=n_inner, shuffle=True, seed=self.seed
            ).split(train_raw)
        inner_folds = suite_plan.inner_fold_splits[fold_idx]

        oof_true: List[Any] = []
        oof_scores: List[float] = []

        for inner_idx, (inner_train_raw, inner_val_raw) in enumerate(inner_folds, start=1):
            inner_cache = suite_plan.inner_caches.setdefault(
                (fold_idx, inner_idx), _SplitExecutionCache()
            )
            inner_train, inner_val = self._get_preprocessed_pair(
                spec, inner_train_raw, inner_val_raw, inner_cache
            )

            if isinstance(probe, KNNClassifier):
                clf = spec.builder()
                assert isinstance(clf, KNNClassifier)
                clf.fit(inner_train)
                nb_key = (spec.scaler, clf.metric)
                if nb_key not in inner_cache.knn_neighbors:
                    max_k = suite_plan.max_k_by_scaler_metric.get(nb_key, clf.k)
                    inner_cache.knn_neighbors[nb_key] = clf.kneighbors_raw(
                        inner_val, n_neighbors=max_k
                    )
                neighbors_all = inner_cache.knn_neighbors[nb_key]
                _, probas = clf.predict_and_proba_from_neighbors(neighbors_all)
                pos_idx = (
                    clf.classes.index(self.positive_label)
                    if self.positive_label in clf.classes
                    else 1
                )
                oof_scores.extend(row[pos_idx] for row in probas)
                oof_true.extend(inner_val.get_labels())

            else:
                assert isinstance(probe, DecisionTreeClassifier)
                dt_key = _dt_structure_key(spec.scaler, probe)
                if dt_key not in inner_cache.dt_count_trees:
                    dt_fit = spec.builder()
                    assert isinstance(dt_fit, DecisionTreeClassifier)
                    dt_fit.fit(inner_train)
                    assert dt_fit.root is not None
                    count_root = _build_count_tree(
                        dt_fit.root,
                        inner_train.instances,
                        dt_fit._class_to_idx,
                        len(dt_fit.classes),
                    )
                    inner_cache.dt_count_trees[dt_key] = (
                        count_root,
                        list(dt_fit.classes),
                        dt_fit.n_features_,
                    )

                count_root, classes, n_features = inner_cache.dt_count_trees[dt_key]
                if dt_key not in inner_cache.dt_val_leaf_counts:
                    inner_cache.dt_val_leaf_counts[dt_key] = [
                        _traverse_count_leaf(count_root, inst, n_features)
                        for inst in inner_val
                    ]

                leaf_counts = inner_cache.dt_val_leaf_counts[dt_key]
                n_classes = len(classes)
                pos_idx = (
                    classes.index(self.positive_label)
                    if self.positive_label in classes
                    else 1
                )
                alpha = probe.laplace_smoothing
                for counts, total in leaf_counts:
                    if total == 0:
                        oof_scores.append(1.0 / n_classes)
                    else:
                        oof_scores.append((counts[pos_idx] + alpha) / (total + alpha * n_classes))
                oof_true.extend(inner_val.get_labels())

        best_thresh, _ = self.tuner.find_optimal_threshold(oof_true, oof_scores)
        suite_plan.oof_threshold_cache[cache_lookup_key] = best_thresh
        return best_thresh

    def evaluate_model(
        self,
        spec: ModelSpec,
        _suite_plan: Optional[_SuiteExecutionPlan] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Evaluates a single ModelSpec across all stratified folds (both untuned and threshold-tuned)."""
        fold_records: List[Dict[str, Any]] = []
        max_k_lookup = _suite_plan.max_k_by_scaler_metric if _suite_plan is not None else None

        for fold_idx, (train_raw, val_raw) in enumerate(self.folds, start=1):
            outer_cache = (
                _suite_plan.outer_caches.setdefault(fold_idx, _SplitExecutionCache())
                if _suite_plan is not None
                else None
            )

            opt_thresh = self._compute_oof_threshold(
                spec=spec,
                fold_idx=fold_idx,
                train_raw=train_raw,
                suite_plan=_suite_plan,
            )

            train_ds, val_ds = self._get_preprocessed_pair(
                spec=spec,
                train_raw=train_raw,
                val_raw=val_raw,
                split_cache=outer_cache,
            )

            clf, y_pred, probas, fit_ms, predict_ms = self._fit_and_predict_cached(
                spec=spec,
                train_ds=train_ds,
                val_ds=val_ds,
                split_cache=outer_cache,
                max_k_lookup=max_k_lookup,
            )

            if _suite_plan is not None:
                if spec.name not in _suite_plan.peak_kb_cache:
                    _suite_plan.peak_kb_cache[spec.name] = self._measure_peak_kb_once(
                        spec, train_ds, val_ds
                    )
                peak_kb = _suite_plan.peak_kb_cache[spec.name]
            else:
                peak_kb = self._measure_peak_kb_once(spec, train_ds, val_ds)

            pos_idx = (
                clf.classes.index(self.positive_label)
                if hasattr(clf, "classes") and self.positive_label in clf.classes
                else 1
            )
            y_scores = [row[pos_idx] for row in probas]
            y_true = val_ds.get_labels()

            base_metrics = ClassificationMetrics.evaluate(
                y_true=y_true,
                y_pred=y_pred,
                y_scores=y_scores,
                positive_label=self.positive_label,
                cost_fp=self.cost_fp,
                cost_fn=self.cost_fn,
            )

            y_pred_tuned = ClassificationMetrics.apply_threshold(
                y_scores=y_scores,
                threshold=opt_thresh,
                positive_label=self.positive_label,
                negative_label=self.negative_label,
            )
            tuned_metrics = ClassificationMetrics.evaluate(
                y_true=y_true,
                y_pred=y_pred_tuned,
                y_scores=y_scores,
                positive_label=self.positive_label,
                cost_fp=self.cost_fp,
                cost_fn=self.cost_fn,
            )

            per_query_us = (predict_ms * 1000.0) / len(val_ds) if len(val_ds) > 0 else 0.0

            fold_record: Dict[str, Any] = {
                "dataset": self.dataset_name,
                "model": spec.name,
                "family": spec.family,
                "group": spec.group,
                "scaler": spec.scaler,
                "fold": fold_idx,
                "n_train": len(train_ds),
                "n_val": len(val_ds),
                **base_metrics,
                "optimal_threshold": round(opt_thresh, 6),
                "tuned_tp": tuned_metrics["tp"],
                "tuned_fp": tuned_metrics["fp"],
                "tuned_tn": tuned_metrics["tn"],
                "tuned_fn": tuned_metrics["fn"],
                "tuned_accuracy": tuned_metrics["accuracy"],
                "tuned_balanced_accuracy": tuned_metrics["balanced_accuracy"],
                "tuned_precision": tuned_metrics["precision"],
                "tuned_recall": tuned_metrics["recall"],
                "tuned_specificity": tuned_metrics["specificity"],
                "tuned_f1": tuned_metrics["f1"],
                "tuned_total_cost": tuned_metrics["total_cost"],
                "tuned_mean_cost": tuned_metrics["mean_cost"],
                "fit_ms": round(fit_ms, 4),
                "predict_ms": round(predict_ms, 4),
                "per_query_us": round(per_query_us, 2),
                "peak_kb": round(peak_kb, 2),
            }
            fold_records.append(fold_record)

        metric_keys = [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc",
            "mean_cost",
            "total_cost",
            "optimal_threshold",
            "tuned_accuracy",
            "tuned_balanced_accuracy",
            "tuned_precision",
            "tuned_recall",
            "tuned_specificity",
            "tuned_f1",
            "tuned_mean_cost",
            "tuned_total_cost",
            "fit_ms",
            "predict_ms",
            "per_query_us",
            "peak_kb",
        ]

        summary: Dict[str, Any] = {
            "dataset": self.dataset_name,
            "model": spec.name,
            "family": spec.family,
            "group": spec.group,
            "scaler": spec.scaler,
            "n_splits": self.n_splits,
            "seed": self.seed,
            "cost_fp": self.cost_fp,
            "cost_fn": self.cost_fn,
            "total_tp": sum(r["tp"] for r in fold_records),
            "total_fp": sum(r["fp"] for r in fold_records),
            "total_tn": sum(r["tn"] for r in fold_records),
            "total_fn": sum(r["fn"] for r in fold_records),
            "tuned_total_tp": sum(r["tuned_tp"] for r in fold_records),
            "tuned_total_fp": sum(r["tuned_fp"] for r in fold_records),
            "tuned_total_tn": sum(r["tuned_tn"] for r in fold_records),
            "tuned_total_fn": sum(r["tuned_fn"] for r in fold_records),
        }

        for key in metric_keys:
            vals = [float(r[key]) for r in fold_records]
            summary[f"{key}_mean"] = round(statistics.mean(vals), 6)
            summary[f"{key}_std"] = round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0

        return summary, fold_records

    def run_suite(
        self,
        specs: Optional[Sequence[ModelSpec]] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Executes a full benchmark suite and returns structured results."""
        model_specs = list(specs) if specs is not None else build_default_model_suite()
        suite_plan = self._build_suite_plan(model_specs)
        summaries: List[Dict[str, Any]] = []
        all_folds: List[Dict[str, Any]] = []

        labels = self.dataset.get_labels()
        n_total = len(self.dataset)
        n_pos = sum(1 for y in labels if y == self.positive_label)
        n_neg = n_total - n_pos

        if verbose:
            print(f"=== BENCHMARK RUN: {self.dataset_name} ===")
            print(
                f"Instances: {n_total} | Features: {self.dataset.num_features} | "
                f"Default (1): {n_pos} ({n_pos / n_total:.2%}) | Non-Default (0): {n_neg} ({n_neg / n_total:.2%})"
            )
            print(
                f"Validation: Stratified {self.n_splits}-Fold CV (seed={self.seed}) | "
                f"Cost Matrix: C_FP={self.cost_fp}, C_FN={self.cost_fn} | "
                f"Bayes Cutoff: {self.tuner.bayes_optimal_threshold:.4f}\n"
            )
            header = (
                f"{'Model':<62} {'BalAcc':>7} {'AUC':>7} {'BaseCost':>9} "
                f"{'OptThr':>7} {'TunedCost':>9} {'TunedRec':>8} {'Fit(ms)':>8} {'Pred(ms)':>9}"
            )
            print(header)
            print("-" * len(header))

        for spec in model_specs:
            summary, fold_records = self.evaluate_model(spec, _suite_plan=suite_plan)
            summaries.append(summary)
            all_folds.extend(fold_records)

            if verbose:
                print(
                    f"{summary['model']:<62} "
                    f"{summary['balanced_accuracy_mean']:>7.4f} "
                    f"{summary['roc_auc_mean']:>7.4f} "
                    f"{summary['mean_cost_mean']:>9.4f} "
                    f"{summary['optimal_threshold_mean']:>7.4f} "
                    f"{summary['tuned_mean_cost_mean']:>9.4f} "
                    f"{summary['tuned_recall_mean']:>8.4f} "
                    f"{summary['fit_ms_mean']:>8.2f} "
                    f"{summary['predict_ms_mean']:>9.2f}"
                )

        return {
            "metadata": {
                "dataset": self.dataset_name,
                "n_instances": n_total,
                "n_features": self.dataset.num_features,
                "n_default": n_pos,
                "n_non_default": n_neg,
                "default_rate": round(n_pos / n_total, 6) if n_total else 0.0,
                "n_splits": self.n_splits,
                "seed": self.seed,
                "cost_fp": self.cost_fp,
                "cost_fn": self.cost_fn,
                "bayes_threshold": round(self.tuner.bayes_optimal_threshold, 6),
                "tune_thresholds": self.tune_thresholds,
                "inner_splits": self.inner_splits,
            },
            "summaries": summaries,
            "folds": all_folds,
        }

    @staticmethod
    def export_results(
        results: Dict[str, Any],
        output_dir: str,
        prefix: str = "tuned_benchmark",
    ) -> Dict[str, str]:
        """Delegates benchmark artifact persistence to ResultExporter."""
        return ResultExporter.export(results=results, output_dir=output_dir, prefix=prefix)