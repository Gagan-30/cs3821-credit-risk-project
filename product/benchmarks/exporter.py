import csv
import json
from pathlib import Path
from typing import Any, Dict


class ResultExporter:
    """Handles persistence of aggregated benchmark summaries, fold metrics, and JSON payloads."""

    @staticmethod
    def export(
        results: Dict[str, Any],
        output_dir: str,
        prefix: str = "tuned_benchmark",
    ) -> Dict[str, str]:
        """Exports aggregated summaries and fold-level raw metrics to CSV and JSON files."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary_csv = out_path / f"{prefix}_results.csv"
        folds_csv = out_path / f"{prefix}_folds.csv"
        full_json = out_path / f"{prefix}_results.json"

        summaries = results.get("summaries", [])
        folds = results.get("folds", [])

        if summaries:
            with open(summary_csv, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
                writer.writeheader()
                writer.writerows(summaries)

        if folds:
            with open(folds_csv, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(folds[0].keys()))
                writer.writeheader()
                writer.writerows(folds)

        with open(full_json, mode="w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        return {
            "summary_csv": str(summary_csv),
            "folds_csv": str(folds_csv),
            "full_json": str(full_json),
        }
