import math
from typing import Any, List, Sequence, Tuple

from ..dataset import Dataset
from .metrics import ClassificationMetrics
from .model_spec import ModelSpec
from .splitter import StratifiedKFold


class ThresholdTuner:
    """
    Leakage-free decision threshold optimizer for asymmetric classification costs.
    Selects the probability cutoff minimizing expected Cost/Ex via inner Stratified K-Fold
    out-of-fold (OOF) probability estimation on the training partition only.
    """

    def __init__(
        self,
        cost_fp: float = 1.0,
        cost_fn: float = 5.0,
        positive_label: Any = 1,
        negative_label: Any = 0,
        inner_splits: int = 5,
        seed: int = 42,
    ):
        self.cost_fp: float = cost_fp
        self.cost_fn: float = cost_fn
        self.positive_label: Any = positive_label
        self.negative_label: Any = negative_label
        self.inner_splits: int = inner_splits
        self.seed: int = seed

    @property
    def bayes_optimal_threshold(self) -> float:
        """Theoretical minimum-risk cutoff C_FP / (C_FP + C_FN) for calibrated probabilities."""
        denom = self.cost_fp + self.cost_fn
        return self.cost_fp / denom if denom > 0 else 0.5

    def find_optimal_threshold(
        self,
        y_true: Sequence[Any],
        y_scores: Sequence[float],
    ) -> Tuple[float, float]:
        """
        Sweeps candidate cutoffs over (y_true, y_scores) and returns
        (best_threshold, best_mean_cost). Ties break toward higher Balanced Accuracy,
        then proximity to the Bayes-optimal threshold.
        """
        n = len(y_true)
        if n == 0:
            return self.bayes_optimal_threshold, 0.0

        bayes_t = self.bayes_optimal_threshold
        unique_scores = sorted(set(float(s) for s in y_scores))
        midpoints = [0.5 * (unique_scores[i] + unique_scores[i + 1]) for i in range(len(unique_scores) - 1)]
        grid = [round(i * 0.01, 4) for i in range(1, 100)]
        candidates = sorted(set([bayes_t, 0.5] + unique_scores + midpoints + grid))

        best_thresh = bayes_t
        best_cost = float("inf")
        best_bal_acc = -1.0
        best_dist = float("inf")

        for thresh in candidates:
            tp = fp = tn = fn = 0
            for actual, score in zip(y_true, y_scores):
                actual_pos = actual == self.positive_label
                pred_pos = score >= thresh
                if actual_pos and pred_pos:
                    tp += 1
                elif not actual_pos and pred_pos:
                    fp += 1
                elif not actual_pos and not pred_pos:
                    tn += 1
                else:
                    fn += 1

            mean_cost = (self.cost_fp * fp + self.cost_fn * fn) / n
            bal_acc = ClassificationMetrics.balanced_accuracy(tp, fp, tn, fn)
            dist_bayes = abs(thresh - bayes_t)

            if (
                mean_cost < best_cost - 1e-12
                or (
                    math.isclose(mean_cost, best_cost, rel_tol=1e-12, abs_tol=1e-12)
                    and (
                        bal_acc > best_bal_acc + 1e-12
                        or (
                            math.isclose(bal_acc, best_bal_acc, rel_tol=1e-12, abs_tol=1e-12)
                            and dist_bayes < best_dist
                        )
                    )
                )
            ):
                best_cost = mean_cost
                best_bal_acc = bal_acc
                best_dist = dist_bayes
                best_thresh = thresh

        return best_thresh, best_cost

    def fit_optimal_threshold(self, spec: ModelSpec, train_raw: Dataset) -> float:
        """
        Generates leakage-free out-of-fold probabilities on train_raw and returns
        the cost-minimizing decision threshold for spec.
        """
        n_splits = min(self.inner_splits, len(train_raw))
        if n_splits < 2:
            return self.bayes_optimal_threshold

        inner_folds = StratifiedKFold(n_splits=n_splits, shuffle=True, seed=self.seed).split(train_raw)
        oof_true: List[Any] = []
        oof_scores: List[float] = []

        for inner_train_raw, inner_val_raw in inner_folds:
            prep = spec.create_preprocessor()
            if prep is not None:
                inner_train = prep.fit_transform(inner_train_raw)
                inner_val = prep.transform(inner_val_raw)
            else:
                inner_train = inner_train_raw
                inner_val = inner_val_raw

            clf = spec.builder()
            clf.fit(inner_train)
            probas = clf.predict_proba(inner_val)
            pos_idx = (
                clf.classes.index(self.positive_label)
                if hasattr(clf, "classes") and self.positive_label in clf.classes
                else 1
            )
            oof_scores.extend(row[pos_idx] for row in probas)
            oof_true.extend(inner_val.get_labels())

        best_thresh, _ = self.find_optimal_threshold(oof_true, oof_scores)
        return best_thresh
