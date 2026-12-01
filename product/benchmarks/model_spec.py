from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from ..classifier import Classifier
from ..preprocessors import BasePreprocessor, MinMaxScaler, ZScoreStandardizer


@dataclass
class ModelSpec:
    """Declarative specification for a classifier + preprocessing pipeline configuration."""

    name: str
    family: str
    builder: Callable[[], Classifier]
    scaler: str = "none"  # "none", "minmax", or "zscore"
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    group: str = "baseline"

    def create_preprocessor(self) -> Optional[BasePreprocessor]:
        if self.scaler == "none":
            return None
        if self.scaler == "minmax":
            return MinMaxScaler()
        if self.scaler == "zscore":
            return ZScoreStandardizer()
        raise ValueError(f"Unsupported scaler '{self.scaler}'. Expected 'none', 'minmax', or 'zscore'.")
