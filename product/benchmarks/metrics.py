import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ClassificationMetrics:
    """
    Pure-Python credit scoring evaluation engine computing confusion matrices,
    threshold-dependent classification metrics, ROC-AUC, and asymmetric cost loss.
    """

    @staticmethod
    def confusion_matrix(
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
        positive_label: Any = 1,
    ) -> Tuple[int, int, int, int]:
        """Returns (TP, FP, TN, FN) with positive_label representing borrower default."""
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have equal length.")

        tp = fp = tn = fn = 0
        for actual, pred in zip(y_true, y_pred):
            actual_pos = actual == positive_label
            pred_pos = pred == positive_label
            if actual_pos and pred_pos:
                tp += 1
            elif not actual_pos and pred_pos:
                fp += 1
            elif not actual_pos and not pred_pos:
                tn += 1
            else:
                fn += 1
        return tp, fp, tn, fn

    @staticmethod
    def accuracy(tp: int, fp: int, tn: int, fn: int) -> float:
        total = tp + fp + tn + fn
        return (tp + tn) / total if total > 0 else 0.0

    @staticmethod
    def precision(tp: int, fp: int) -> float:
        denom = tp + fp
        return tp / denom if denom > 0 else 0.0

    @staticmethod
    def recall(tp: int, fn: int) -> float:
        """True Positive Rate (Sensitivity / Default Detection Rate)."""
        denom = tp + fn
        return tp / denom if denom > 0 else 0.0

    @staticmethod
    def specificity(tn: int, fp: int) -> float:
        """True Negative Rate (Creditworthy Approval Rate)."""
        denom = tn + fp
        return tn / denom if denom > 0 else 0.0

    @staticmethod
    def balanced_accuracy(tp: int, fp: int, tn: int, fn: int) -> float:
        tpr = ClassificationMetrics.recall(tp, fn)
        tnr = ClassificationMetrics.specificity(tn, fp)
        return 0.5 * (tpr + tnr)

    @staticmethod
    def f1_score(tp: int, fp: int, tn: int, fn: int) -> float:
        prec = ClassificationMetrics.precision(tp, fp)
        rec = ClassificationMetrics.recall(tp, fn)
        denom = prec + rec
        return (2.0 * prec * rec) / denom if denom > 0 else 0.0

    @staticmethod
    def asymmetric_cost(
        fp: int,
        fn: int,
        n_samples: int,
        cost_fp: float = 1.0,
        cost_fn: float = 5.0,
    ) -> Tuple[float, float]:
        """
        Computes (total_cost, mean_cost_per_applicant) under asymmetric credit error costs.
        Default weights follow Hofmann (1994): C_FN = 5 (granting credit to a defaulter),
        C_FP = 1 (rejecting a creditworthy applicant).
        """
        total_cost = (cost_fp * fp) + (cost_fn * fn)
        mean_cost = total_cost / n_samples if n_samples > 0 else 0.0
        return total_cost, mean_cost
