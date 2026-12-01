import random
from typing import Any, Dict, List, Tuple

from ..dataset import Dataset
from ..instance import Instance


class StratifiedKFold:
    """
    Deterministic Stratified K-Fold cross-validation splitter preserving class proportions
    across every fold without external library dependencies.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, seed: int = 42):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits: int = n_splits
        self.shuffle: bool = shuffle
        self.seed: int = seed

    def split(self, dataset: Dataset) -> List[Tuple[Dataset, Dataset]]:
        """Generates (train_dataset, val_dataset) tuples for each fold."""
        if len(dataset) < self.n_splits:
            raise ValueError("Dataset size cannot be smaller than n_splits.")

        by_class: Dict[Any, List[Instance]] = {}
        for inst in dataset:
            by_class.setdefault(inst.label, []).append(inst)

        rng = random.Random(self.seed)
        folds: List[List[Instance]] = [[] for _ in range(self.n_splits)]

        for label in sorted(by_class.keys(), key=lambda x: str(x)):
            class_items = list(by_class[label])
            if self.shuffle:
                rng.shuffle(class_items)
            for idx, inst in enumerate(class_items):
                folds[idx % self.n_splits].append(inst)

        splits: List[Tuple[Dataset, Dataset]] = []
        for fold_idx in range(self.n_splits):
            val_instances = list(folds[fold_idx])
            train_instances: List[Instance] = []
            for other_idx in range(self.n_splits):
                if other_idx != fold_idx:
                    train_instances.extend(folds[other_idx])

            if self.shuffle:
                rng.shuffle(train_instances)
                rng.shuffle(val_instances)

            splits.append((
                Dataset(instances=train_instances, feature_names=list(dataset.feature_names)),
                Dataset(instances=val_instances, feature_names=list(dataset.feature_names)),
            ))

        return splits
