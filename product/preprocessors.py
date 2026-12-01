import math
from abc import ABC, abstractmethod
from typing import List
from .dataset import Dataset
from .instance import Instance


class BasePreprocessor(ABC):
    """Abstract base class for stateful feature preprocessors."""

    def __init__(self):
        self.is_fitted: bool = False
        self.n_features_: int = 0

    @abstractmethod
    def fit(self, dataset: Dataset) -> None:
        pass

    @abstractmethod
    def transform(self, dataset: Dataset) -> Dataset:
        pass

    def fit_transform(self, dataset: Dataset) -> Dataset:
        self.fit(dataset)
        return self.transform(dataset)

    def _validate_transform_dataset(self, dataset: Dataset) -> None:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")
        if len(dataset) > 0 and dataset.num_features != self.n_features_:
            raise ValueError(
                f"Feature count mismatch: fitted on {self.n_features_} features, got {dataset.num_features}."
            )


class MinMaxScaler(BasePreprocessor):
    """Scales feature vectors to the [0, 1] range."""

    def __init__(self):
        super().__init__()
        self.mins: List[float] = []
        self.maxs: List[float] = []

    def fit(self, dataset: Dataset) -> None:
        if len(dataset) == 0:
            raise ValueError("Cannot fit on an empty Dataset.")

        num_features = dataset.num_features
        self.n_features_ = num_features
        self.mins = [float("inf")] * num_features
        self.maxs = [float("-inf")] * num_features

        for inst in dataset:
            for i, val in enumerate(inst.features):
                if val < self.mins[i]:
                    self.mins[i] = val
                if val > self.maxs[i]:
                    self.maxs[i] = val

        self.is_fitted = True

    def transform(self, dataset: Dataset) -> Dataset:
        self._validate_transform_dataset(dataset)

        scaled_dataset = Dataset(feature_names=list(dataset.feature_names))
        ranges = [self.maxs[i] - self.mins[i] for i in range(self.n_features_)]
        for inst in dataset:
            scaled_feats = [
                (val - self.mins[i]) / ranges[i] if ranges[i] != 0.0 else 0.0
                for i, val in enumerate(inst.features)
            ]
            scaled_dataset.add(Instance(features=scaled_feats, label=inst.label, meta=dict(inst.meta)))

        return scaled_dataset


class ZScoreStandardizer(BasePreprocessor):
    """Standardizes features to zero mean and unit variance (std = 1)."""

    def __init__(self):
        super().__init__()
        self.means: List[float] = []
        self.stds: List[float] = []

    def fit(self, dataset: Dataset) -> None:
        if len(dataset) == 0:
            raise ValueError("Cannot fit on an empty Dataset.")

        num_instances = len(dataset)
        num_features = dataset.num_features
        self.n_features_ = num_features

        sums = [0.0] * num_features
        for inst in dataset:
            for i, val in enumerate(inst.features):
                sums[i] += val
        self.means = [s / num_instances for s in sums]

        var_sums = [0.0] * num_features
        for inst in dataset:
            for i, val in enumerate(inst.features):
                diff = val - self.means[i]
                var_sums[i] += diff * diff

        self.stds = [math.sqrt(v / num_instances) for v in var_sums]
        self.is_fitted = True

    def transform(self, dataset: Dataset) -> Dataset:
        self._validate_transform_dataset(dataset)

        scaled_dataset = Dataset(feature_names=list(dataset.feature_names))
        for inst in dataset:
            scaled_feats = [
                (val - self.means[i]) / self.stds[i] if self.stds[i] != 0.0 else 0.0
                for i, val in enumerate(inst.features)
            ]
            scaled_dataset.add(Instance(features=scaled_feats, label=inst.label, meta=dict(inst.meta)))

        return scaled_dataset