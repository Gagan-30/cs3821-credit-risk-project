import math
from typing import List, Optional, Any


class Instance:
    """Represents a single feature vector and target label."""

    __slots__ = ("features", "label", "meta")

    def __init__(
        self,
        features: List[float],
        label: Optional[Any] = None,
        meta: Optional[dict] = None
    ):
        converted: List[float] = []
        for x in features:
            val = float(x)
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"Feature values must be finite numbers, got {x!r}.")
            converted.append(val)
        self.features: List[float] = converted
        self.label: Optional[Any] = label
        self.meta: dict = dict(meta) if meta is not None else {}

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> float:
        return self.features[idx]

    def __repr__(self) -> str:
        return f"Instance(features_count={len(self.features)}, label={self.label})"