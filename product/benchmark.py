import argparse
import csv
import json
import math
import random
import statistics
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .classifier import Classifier
from .dataset import Dataset
from .datasets import CREDIT_CARD_XLS_PATH, load_credit_card_default
from .decision_tree import DecisionTreeClassifier
from .instance import Instance
from .knn import KNNClassifier
from .preprocessors import BasePreprocessor, MinMaxScaler, ZScoreStandardizer
from .xls_parser import XLSParser

GERMAN_CREDIT_FEATURE_NAMES: List[str] = [
    "checking_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment_since", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age_years", "other_installment_plans", "housing", "existing_credits",
    "job", "num_dependents", "own_telephone", "foreign_worker",
]

GERMAN_CATEGORICAL_MAP: Dict[str, float] = {
    "A11": 1.0, "A12": 2.0, "A13": 3.0, "A14": 4.0,
    "A30": 0.0, "A31": 1.0, "A32": 2.0, "A33": 3.0, "A34": 4.0,
    "A40": 0.0, "A41": 1.0, "A42": 2.0, "A43": 3.0, "A44": 4.0,
    "A45": 5.0, "A46": 6.0, "A47": 7.0, "A48": 8.0, "A49": 9.0, "A410": 10.0,
    "A61": 1.0, "A62": 2.0, "A63": 3.0, "A64": 4.0, "A65": 5.0,
    "A71": 1.0, "A72": 2.0, "A73": 3.0, "A74": 4.0, "A75": 5.0,
    "A91": 1.0, "A92": 2.0, "A93": 3.0, "A94": 4.0, "A95": 5.0,
    "A101": 1.0, "A102": 2.0, "A103": 3.0,
    "A121": 1.0, "A122": 2.0, "A123": 3.0, "A124": 4.0,
    "A141": 1.0, "A142": 2.0, "A143": 3.0,
    "A151": 1.0, "A152": 2.0, "A153": 3.0,
    "A171": 1.0, "A172": 2.0, "A173": 3.0, "A174": 4.0,
    "A191": 0.0, "A192": 1.0,
    "A201": 1.0, "A202": 0.0,
}

