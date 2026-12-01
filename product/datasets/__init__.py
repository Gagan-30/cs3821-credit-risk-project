from pathlib import Path
from typing import Any, Dict, Optional
from ..dataset import Dataset
from ..instance import Instance
from ..xls_parser import XLSParser

CREDIT_CARD_XLS_PATH: str = str(
    Path(__file__).resolve().parent / "default of credit card clients.xls"
)


def load_credit_card_default(
    filepath: str = CREDIT_CARD_XLS_PATH,
    sheet_name: str = "Data",
    clean_categories: bool = True,
    rename_pay0: bool = True,
    limit: Optional[int] = None,
) -> Dataset:
    """Convenience loader for the bundled UCI Default of Credit Card Clients dataset."""
    return XLSParser.load_credit_card_default(
        filepath=filepath,
        sheet_name=sheet_name,
        clean_categories=clean_categories,
        rename_pay0=rename_pay0,
        limit=limit,
    )

def resolve_german_credit_path() -> str:
    """Return the conventional location for a user-provided German Credit workbook."""
    return str(Path(__file__).resolve().parent / "german_credit.xls")


def load_german_credit(filepath: str, sheet_name: Optional[str] = None) -> Dataset:
    """Load a German Credit workbook with 20 attributes and a target in its final column.

    Accepts a headed Excel table or the headerless 20-attribute Statlog layout.
    Categorical attributes are deterministically encoded from their observed values;
    standard Statlog target values 1 (good) and 2 (bad) become 0 and 1, while
    existing {0, 1} targets are preserved.
    """
    rows = XLSParser._read_sheet_rows(filepath, sheet_name=sheet_name)
    rows = [row for row in rows if row and any(not XLSParser._is_blank_cell(value) for value in row)]
    if not rows:
        raise ValueError(f"No data found in German Credit workbook: {filepath}")

    def numeric(value: Any) -> bool:
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False

    has_header = not all(numeric(value) for value in rows[0])
    headers = [str(value).strip() for value in rows[0]] if has_header else []
    data_rows = rows[1:] if has_header else rows
    if not data_rows:
        raise ValueError(f"No data rows found in German Credit workbook: {filepath}")
    if len(data_rows[0]) < 2:
        raise ValueError("German Credit rows must contain features and a target column.")
    width = len(data_rows[0])
    if any(len(row) != width for row in data_rows):
        raise ValueError("German Credit workbook has inconsistent row widths.")

    feature_names = headers[:-1] if headers else [f"feature_{i + 1}" for i in range(width - 1)]
    feature_offset = 1 if feature_names and feature_names[0].strip().lower() in {"id", "index"} else 0
    feature_names = feature_names[feature_offset:]
    raw_features = [row[feature_offset:-1] for row in data_rows]

    categories = []
    for col in range(len(feature_names)):
        vals = [row[col] for row in raw_features]
        if all(numeric(v) for v in vals):
            categories.append(None)
        else:
            categories.append({value: i for i, value in enumerate(sorted(set(vals), key=str))})

    target_values = [row[-1] for row in data_rows]
    all_targets_numeric = all(numeric(v) for v in target_values)
    target_map: Dict[Any, int] = {}

    if all_targets_numeric:
        unique_int_targets = {int(float(v)) for v in target_values}
        if unique_int_targets == {1, 2}:
            # Statlog German Credit convention: 1 = good (0), 2 = bad (1)
            for v in target_values:
                target_map[v] = int(float(v)) - 1
        elif unique_int_targets == {0, 1}:
            for v in target_values:
                target_map[v] = int(float(v))
        elif len(unique_int_targets) == 2:
            sorted_t = sorted(unique_int_targets)
            for v in target_values:
                target_map[v] = 0 if int(float(v)) == sorted_t[0] else 1
        else:
            raise ValueError("German Credit target must contain exactly two classes.")
    else:
        positive_tokens = {"bad", "default", "yes", "true", "2"}
        negative_tokens = {"good", "non-default", "no", "false", "1"}
        unique_raw = list(dict.fromkeys(target_values))
        if len(unique_raw) != 2:
            raise ValueError("German Credit target must contain exactly two classes.")
        norm_tokens = {v: str(v).strip().lower() for v in unique_raw}
        if all(t in positive_tokens | negative_tokens for t in norm_tokens.values()):
            for v, tok in norm_tokens.items():
                target_map[v] = 1 if tok in positive_tokens else 0
        else:
            sorted_raw = sorted(unique_raw, key=str)
            target_map[sorted_raw[0]] = 0
            target_map[sorted_raw[1]] = 1

    ds = Dataset(feature_names=feature_names)
    for i, row in enumerate(data_rows):
        features = [
            float(value) if categories[j] is None else float(categories[j][value])
            for j, value in enumerate(raw_features[i])
        ]
        ds.add(Instance(features=features, label=target_map[row[-1]]))

    if not ds or len(set(ds.get_labels())) != 2:
        raise ValueError("German Credit target must contain exactly two classes.")
    return ds

__all__ = [
    "CREDIT_CARD_XLS_PATH",
    "load_credit_card_default",
    "load_german_credit",
    "resolve_german_credit_path",
]