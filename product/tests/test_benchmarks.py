import os
import tempfile
import unittest

from product.benchmarks import (
    BenchmarkRunner,
    ClassificationMetrics,
    ModelSpec,
    ModelSuiteBuilder,
    ResultExporter,
    StratifiedKFold,
    ThresholdTuner,
    build_default_model_suite,
)
from product.tests.synthetic_data import generate_quadrant_clusters


class TestBenchmarksPackage(unittest.TestCase):
    """Verifies modular benchmarks package, updated model suite, and result export."""

    def test_default_model_suite_contains_laplace_and_even_k(self):
        suite = build_default_model_suite()
        names = [spec.name for spec in suite]

        # Check even-k tie-breaker configurations exist for k=2, 4, 6 across all 4 policies
        even_specs = [s for s in suite if s.hyperparams.get("is_even_k")]
        self.assertEqual(len(even_specs), 12)
        even_tie_breakers = {s.hyperparams["tie_breaker"] for s in even_specs}
        self.assertEqual(
            even_tie_breakers,
            {"majority", "distance_weighted", "neighbor_reduction", "class_prior"},
        )

        # Check Laplace-smoothed Decision Trees exist for alpha > 0
        laplace_specs = [
            s for s in suite
            if s.family == "DecisionTree" and s.hyperparams.get("laplace_smoothing", 0.0) > 0.0
        ]
        self.assertGreaterEqual(len(laplace_specs), 12)
        self.assertIn("DecisionTree (Gini, Unbounded, Laplace=1.0)", names)
        self.assertIn("DecisionTree (Entropy, Unbounded, Laplace=1.0)", names)

    def test_runner_and_exporter_end_to_end(self):
        ds = generate_quadrant_clusters(n_samples=60, seed=42)
        runner = BenchmarkRunner(
            dataset=ds,
            dataset_name="Synthetic_Quadrant_60",
            n_splits=3,
            seed=42,
            tune_thresholds=True,
            inner_splits=2,
        )
        subset_specs = [
            ModelSuiteBuilder.build_even_knn_tie_breaker_suite(even_ks=(2,))[0],
            ModelSuiteBuilder.build_laplace_decision_tree_suite(alphas=(1.0,))[0],
        ]
        results = runner.run_suite(specs=subset_specs, verbose=False)
        self.assertEqual(len(results["summaries"]), 2)
        self.assertEqual(len(results["folds"]), 6)

        with tempfile.TemporaryDirectory() as tmpdir:
            exported = ResultExporter.export(results, output_dir=tmpdir, prefix="unit_test")
            self.assertTrue(os.path.exists(exported["summary_csv"]))
            self.assertTrue(os.path.exists(exported["folds_csv"]))
            self.assertTrue(os.path.exists(exported["full_json"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
