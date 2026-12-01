import random
from typing import List, Tuple, Optional, Any
from .instance import Instance


class Dataset:
    """Collection of Instance objects with utility functions."""

    def __init__(
        self,
        instances: Optional[List[Instance]] = None,
        feature_names: Optional[List[str]] = None
    ):
        self.instances: List[Instance] = []
        self.feature_names: List[str] = list(feature_names) if feature_names is not None else []
        if instances is not None:
            for inst in instances:
                self.add(inst)

    def add(self, instance: Instance) -> None:
        if self.instances and len(instance) != len(self.instances[0]):
            raise ValueError(
                f"Inconsistent feature count: expected {len(self.instances[0])}, got {len(instance)}."
            )
        if self.feature_names and len(instance) != len(self.feature_names):
            raise ValueError(
                f"Instance feature count ({len(instance)}) does not match feature_names ({len(self.feature_names)})."
            )
        self.instances.append(instance)

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> Instance:
        return self.instances[idx]

    def __repr__(self) -> str:
        return f"Dataset(instances={len(self.instances)}, features={self.num_features})"

    @property
    def num_features(self) -> int:
        if self.instances:
            return len(self.instances[0])
        return len(self.feature_names)

    def get_features_matrix(self) -> List[List[float]]:
        return [list(inst.features) for inst in self.instances]

    def get_labels(self) -> List[Any]:
        return [inst.label for inst in self.instances]

    def get_column(self, col_idx: int) -> List[float]:
        return [inst.features[col_idx] for inst in self.instances]

    def shuffle(self, seed: Optional[int] = None) -> None:
        rng = random.Random(seed)
        rng.shuffle(self.instances)

    def split(self, ratio: float) -> Tuple["Dataset", "Dataset"]:
        if not (0.0 < ratio < 1.0):
            raise ValueError("ratio must be strictly between 0.0 and 1.0.")
        if len(self.instances) < 2:
            raise ValueError("Dataset must contain at least 2 instances to split.")
        split_idx = int(len(self.instances) * ratio)
        split_idx = max(1, min(len(self.instances) - 1, split_idx))
        d1 = Dataset(self.instances[:split_idx], list(self.feature_names))
        d2 = Dataset(self.instances[split_idx:], list(self.feature_names))
        return d1, d2