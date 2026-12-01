import csv
from typing import Optional, List, Any, Dict, Union
from .dataset import Dataset
from .instance import Instance


class CSVParser:
    """Parses flat CSV files into Dataset objects."""

    @staticmethod
    def _parse_numeric_label(raw: Any) -> Any:
        label_str = str(raw).strip()
        try:
            return int(label_str)
        except ValueError:
            try:
                fval = float(label_str)
                if fval.is_integer():
                    return int(fval)
                return fval
            except ValueError:
                return label_str

    @staticmethod
    def load(
        filepath: str,
        target_col: int = -1,
        has_header: bool = True,
        categorical_map: Optional[Dict[Any, Any]] = None
    ) -> Dataset:
        dataset = Dataset()
        categorical_map = categorical_map or {}
        is_per_column_map = any(isinstance(v, dict) for v in categorical_map.values())

        with open(filepath, mode="r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            headers: Optional[List[str]] = None
            expected_cols: Optional[int] = None
            resolved_target: Optional[int] = None

            if has_header:
                try:
                    headers = [h.strip() for h in next(reader)]
                except StopIteration:
                    raise ValueError(f"CSV file '{filepath}' is empty.")
                if not headers:
                    raise ValueError(f"CSV file '{filepath}' has an empty header row.")
                expected_cols = len(headers)
                resolved_target = target_col if target_col >= 0 else expected_cols + target_col
                if not (0 <= resolved_target < expected_cols):
                    raise ValueError(
                        f"target_col={target_col} is out of bounds for {expected_cols} columns."
                    )
                dataset.feature_names = [h for i, h in enumerate(headers) if i != resolved_target]

            for line_num, row in enumerate(reader, start=2 if has_header else 1):
                if not row or all(val.strip() == "" for val in row):
                    continue

                if expected_cols is None:
                    expected_cols = len(row)
                    resolved_target = target_col if target_col >= 0 else expected_cols + target_col
                    if not (0 <= resolved_target < expected_cols):
                        raise ValueError(
                            f"target_col={target_col} is out of bounds for {expected_cols} columns."
                        )
                elif len(row) != expected_cols:
                    raise ValueError(
                        f"Row {line_num} in '{filepath}' has {len(row)} columns, expected {expected_cols}."
                    )

                assert resolved_target is not None
                raw_label = row[resolved_target]

                parsed_features: List[float] = []
                for col_idx, val in enumerate(row):
                    if col_idx == resolved_target:
                        continue
                    val_str = val.strip()
                    col_map = None
                    if is_per_column_map:
                        col_name = headers[col_idx] if headers is not None else None
                        if col_name in categorical_map and isinstance(categorical_map[col_name], dict):
                            col_map = categorical_map[col_name]
                        elif col_idx in categorical_map and isinstance(categorical_map[col_idx], dict):
                            col_map = categorical_map[col_idx]
                    else:
                        col_map = categorical_map

                    if col_map and val_str in col_map:
                        parsed_features.append(float(col_map[val_str]))
                    else:
                        try:
                            parsed_features.append(float(val_str))
                        except ValueError as exc:
                            raise ValueError(
                                f"Non-numeric feature value {val_str!r} at line {line_num}, column {col_idx}."
                            ) from exc

                label_str = raw_label.strip()
                target_map = None
                if is_per_column_map:
                    target_name = headers[resolved_target] if headers is not None else None
                    if target_name in categorical_map and isinstance(categorical_map[target_name], dict):
                        target_map = categorical_map[target_name]
                    elif resolved_target in categorical_map and isinstance(categorical_map[resolved_target], dict):
                        target_map = categorical_map[resolved_target]
                else:
                    target_map = categorical_map

                mapped_label: Any = target_map.get(label_str, label_str) if target_map else label_str
                parsed_label = CSVParser._parse_numeric_label(mapped_label)

                dataset.add(Instance(features=parsed_features, label=parsed_label))

        if len(dataset) == 0:
            raise ValueError(f"CSV file '{filepath}' contains no data rows.")

        return dataset