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

    