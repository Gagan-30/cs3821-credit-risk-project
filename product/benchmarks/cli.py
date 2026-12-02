import argparse
import random
from pathlib import Path
from typing import Any, Dict, Optional

from ..dataset import Dataset
from ..datasets import (
    CREDIT_CARD_XLS_PATH,
    load_credit_card_default,
    load_german_credit,
    resolve_german_credit_path,
)
from .exporter import ResultExporter
from .runner import BenchmarkRunner


def stratified_subsample(dataset: Dataset, n_samples: int, seed: int = 42) -> Dataset:
    """Extracts a deterministic stratified subset preserving class proportions."""
    if n_samples <= 0 or n_samples >= len(dataset):
        return Dataset(instances=list(dataset.instances), feature_names=list(dataset.feature_names))

    rng = random.Random(seed)
    zeros = [inst for inst in dataset if inst.label == 0]
    ones = [inst for inst in dataset if inst.label == 1]

    default_ratio = len(ones) / len(dataset)
    n_ones = max(1, int(round(n_samples * default_ratio)))
    n_zeros = max(1, n_samples - n_ones)

    sampled = rng.sample(zeros, min(n_zeros, len(zeros))) + rng.sample(ones, min(n_ones, len(ones)))
    rng.shuffle(sampled)
    return Dataset(instances=sampled, feature_names=list(dataset.feature_names))


def run_baseline_benchmark(
    dataset_choice: str = "credit_card",
    data_path: Optional[str] = None,
    n_samples: Optional[int] = None,
    n_splits: int = 5,
    seed: int = 42,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
    tune_thresholds: bool = True,
    inner_splits: int = 5,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """High-level entry point to load a credit dataset, run benchmarks with threshold tuning, and export results."""
    choice = dataset_choice.lower().strip()
    if choice in ("credit_card", "cc", "default_credit_card"):
        resolved_path = data_path or CREDIT_CARD_XLS_PATH
        raw_ds = load_credit_card_default(filepath=resolved_path)
        base_name = "UCI_Default_Credit_Card_Clients"
    elif choice in ("german", "german_credit", "statlog_german"):
        resolved_path = data_path or resolve_german_credit_path()
        raw_ds = load_german_credit(filepath=resolved_path)
        base_name = "UCI_Statlog_German_Credit"
    else:
        raise ValueError(f"Unsupported dataset '{dataset_choice}'. Use 'credit_card' or 'german'.")

    if n_samples is not None and 0 < n_samples < len(raw_ds):
        eval_ds = stratified_subsample(raw_ds, n_samples=n_samples, seed=seed)
        ds_label = f"{base_name}_Stratified_{len(eval_ds)}"
    else:
        eval_ds = raw_ds
        ds_label = f"{base_name}_Full_{len(eval_ds)}"

    runner = BenchmarkRunner(
        dataset=eval_ds,
        dataset_name=ds_label,
        n_splits=n_splits,
        seed=seed,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
        tune_thresholds=tune_thresholds,
        inner_splits=inner_splits,
    )
    results = runner.run_suite(verbose=verbose)

    if output_dir:
        exported = ResultExporter.export(results, output_dir=output_dir)
        results["exported_files"] = exported
        if verbose:
            print("\nExported benchmark artifacts:")
            for k, path in exported.items():
                print(f" - {k}: {path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone Benchmark & Cost-Sensitive Threshold Tuning Runner"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="credit_card",
        choices=["credit_card", "german"],
        help="Target credit dataset ('credit_card' or 'german').",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional explicit path to the dataset file.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=0,
        help="Stratified sample size (0 uses the complete dataset).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of outer stratified cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=5,
        help="Number of inner stratified folds for OOF threshold tuning (default: 5).",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Use theoretical Bayes cutoff C_FP/(C_FP+C_FN) instead of inner-CV OOF tuning.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic partitioning (default: 42).",
    )
    parser.add_argument(
        "--cost-fp",
        type=float,
        default=1.0,
        help="Asymmetric error cost for False Positives (default: 1.0).",
    )
    parser.add_argument(
        "--cost-fn",
        type=float,
        default=5.0,
        help="Asymmetric error cost for False Negatives (default: 5.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results"),
        help="Directory where CSV and JSON results will be exported.",
    )
    args = parser.parse_args()

    n_samp = None if args.n_samples <= 0 else args.n_samples
    run_baseline_benchmark(
        dataset_choice=args.dataset,
        data_path=args.data_path,
        n_samples=n_samp,
        n_splits=args.folds,
        seed=args.seed,
        cost_fp=args.cost_fp,
        cost_fn=args.cost_fn,
        tune_thresholds=not args.no_tune,
        inner_splits=args.inner_folds,
        output_dir=args.output_dir,
        verbose=True,
    )
