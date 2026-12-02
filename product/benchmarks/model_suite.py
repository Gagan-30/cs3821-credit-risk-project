from typing import List, Sequence

from ..decision_tree import DecisionTreeClassifier
from ..knn import KNNClassifier
from .model_spec import ModelSpec


class ModelSuiteBuilder:
    """
    Factory class assembling modular model configurations for benchmarking:
      1. 1-NN scaling & distance metric ablation
      2. Odd-k k-NN neighborhood & weighting comparison
      3. Even-k k-NN tie-breaker comparison (majority, distance_weighted, neighbor_reduction, class_prior)
      4. Unsmoothed Decision Tree baselines (Gini & Entropy across depth bounds)
      5. Laplace-smoothed Decision Trees (alpha > 0 probability calibration & regularization)
    """

    @staticmethod
    def build_1nn_ablation() -> List[ModelSpec]:
        return [
            ModelSpec(
                name="1-NN (Euclidean, Raw)",
                family="1-NN",
                group="1nn_ablation",
                builder=lambda: KNNClassifier(k=1, metric="euclidean", tie_breaker="majority"),
                scaler="none",
                hyperparams={"k": 1, "metric": "euclidean", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="1-NN (Euclidean, Min-Max)",
                family="1-NN",
                group="1nn_ablation",
                builder=lambda: KNNClassifier(k=1, metric="euclidean", tie_breaker="majority"),
                scaler="minmax",
                hyperparams={"k": 1, "metric": "euclidean", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="1-NN (Euclidean, Z-Score)",
                family="1-NN",
                group="1nn_ablation",
                builder=lambda: KNNClassifier(k=1, metric="euclidean", tie_breaker="majority"),
                scaler="zscore",
                hyperparams={"k": 1, "metric": "euclidean", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="1-NN (Manhattan, Z-Score)",
                family="1-NN",
                group="1nn_ablation",
                builder=lambda: KNNClassifier(k=1, metric="manhattan", tie_breaker="majority"),
                scaler="zscore",
                hyperparams={"k": 1, "metric": "manhattan", "tie_breaker": "majority"},
            ),
        ]

    @staticmethod
    def build_odd_knn_suite() -> List[ModelSpec]:
        return [
            ModelSpec(
                name="k-NN (k=3, Euclidean, Majority, Z-Score)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=3, metric="euclidean", tie_breaker="majority"),
                scaler="zscore",
                hyperparams={"k": 3, "metric": "euclidean", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="k-NN (k=5, Euclidean, Majority, Min-Max)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=5, metric="euclidean", tie_breaker="majority"),
                scaler="minmax",
                hyperparams={"k": 5, "metric": "euclidean", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="k-NN (k=5, Euclidean, Majority, Z-Score)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=5, metric="euclidean", tie_breaker="majority"),
                scaler="zscore",
                hyperparams={"k": 5, "metric": "euclidean", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="k-NN (k=5, Manhattan, Majority, Z-Score)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=5, metric="manhattan", tie_breaker="majority"),
                scaler="zscore",
                hyperparams={"k": 5, "metric": "manhattan", "tie_breaker": "majority"},
            ),
            ModelSpec(
                name="k-NN (k=5, Euclidean, Distance-Weighted, Z-Score)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=5, metric="euclidean", tie_breaker="distance_weighted"),
                scaler="zscore",
                hyperparams={"k": 5, "metric": "euclidean", "tie_breaker": "distance_weighted"},
            ),
            ModelSpec(
                name="k-NN (k=7, Euclidean, Distance-Weighted, Z-Score)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=7, metric="euclidean", tie_breaker="distance_weighted"),
                scaler="zscore",
                hyperparams={"k": 7, "metric": "euclidean", "tie_breaker": "distance_weighted"},
            ),
            ModelSpec(
                name="k-NN (k=11, Euclidean, Distance-Weighted, Z-Score)",
                family="k-NN",
                group="knn_odd_baseline",
                builder=lambda: KNNClassifier(k=11, metric="euclidean", tie_breaker="distance_weighted"),
                scaler="zscore",
                hyperparams={"k": 11, "metric": "euclidean", "tie_breaker": "distance_weighted"},
            ),
        ]

    @staticmethod
    def build_even_knn_tie_breaker_suite(
        even_ks: Sequence[int] = (2, 4, 6),
    ) -> List[ModelSpec]:
        """
        Constructs controlled even-k k-NN configurations comparing all four tie-breaking
        policies where binary vote ties actively occur.
        """
        tie_breakers = [
            ("majority", "Majority"),
            ("distance_weighted", "Distance-Weighted"),
            ("neighbor_reduction", "Neighbor-Reduction"),
            ("class_prior", "Class-Prior"),
        ]
        specs: List[ModelSpec] = []
        for k in even_ks:
            for tb_key, tb_label in tie_breakers:
                specs.append(
                    ModelSpec(
                        name=f"k-NN (k={k}, Euclidean, {tb_label}, Z-Score)",
                        family="k-NN",
                        group="knn_even_tie_breaker",
                        builder=lambda k_val=k, tb_val=tb_key: KNNClassifier(
                            k=k_val,
                            metric="euclidean",
                            tie_breaker=tb_val,
                        ),
                        scaler="zscore",
                        hyperparams={
                            "k": k,
                            "metric": "euclidean",
                            "tie_breaker": tb_key,
                            "is_even_k": True,
                        },
                    )
                )
        return specs

    @staticmethod
    def build_decision_tree_baseline_suite() -> List[ModelSpec]:
        """Constructs unsmoothed (alpha=0.0) Decision Tree baselines across Gini and Entropy."""
        specs: List[ModelSpec] = []
        for criterion, crit_label in (("gini", "Gini"), ("entropy", "Entropy")):
            for max_depth in (2, 3, 5, None):
                depth_label = f"max_depth={max_depth}" if max_depth is not None else "Unbounded"
                specs.append(
                    ModelSpec(
                        name=f"DecisionTree ({crit_label}, {depth_label})",
                        family="DecisionTree",
                        group="dt_unsmoothed_baseline",
                        builder=lambda c=criterion, d=max_depth: DecisionTreeClassifier(
                            criterion=c,
                            max_depth=d,
                            laplace_smoothing=0.0,
                        ),
                        scaler="none",
                        hyperparams={
                            "criterion": criterion,
                            "max_depth": max_depth,
                            "laplace_smoothing": 0.0,
                        },
                    )
                )
        return specs

    @staticmethod
    def build_laplace_decision_tree_suite(
        alphas: Sequence[float] = (0.5, 1.0, 2.0),
    ) -> List[ModelSpec]:
        """
        Constructs Laplace-smoothed Decision Trees across Gini and Entropy to evaluate
        leaf probability calibration and cost-sensitive threshold tuning stability.
        """
        specs: List[ModelSpec] = []
        for criterion, crit_label in (("gini", "Gini"), ("entropy", "Entropy")):
            for max_depth in (3, 5, None):
                depth_label = f"max_depth={max_depth}" if max_depth is not None else "Unbounded"
                for alpha in alphas:
                    specs.append(
                        ModelSpec(
                            name=f"DecisionTree ({crit_label}, {depth_label}, Laplace={alpha})",
                            family="DecisionTree",
                            group="dt_laplace_smoothed",
                            builder=lambda c=criterion, d=max_depth, a=alpha: DecisionTreeClassifier(
                                criterion=c,
                                max_depth=d,
                                laplace_smoothing=a,
                            ),
                            scaler="none",
                            hyperparams={
                                "criterion": criterion,
                                "max_depth": max_depth,
                                "laplace_smoothing": alpha,
                            },
                        )
                    )
        return specs

    @classmethod
    def build_default_suite(cls) -> List[ModelSpec]:
        """
        Assembles the complete benchmark model suite including 1-NN, odd-k k-NN,
        even-k tie-breaker comparisons, unsmoothed Decision Trees, and Laplace-smoothed
        Decision Trees.
        """
        return (
            cls.build_1nn_ablation()
            + cls.build_odd_knn_suite()
            + cls.build_even_knn_tie_breaker_suite()
            + cls.build_decision_tree_baseline_suite()
            + cls.build_laplace_decision_tree_suite()
        )


def build_default_model_suite() -> List[ModelSpec]:
    """Convenience function returning the full default benchmark ModelSpec list."""
    return ModelSuiteBuilder.build_default_suite()
