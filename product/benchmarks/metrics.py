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
        """Returns the overall accuracy of predictions."""
        total = tp + fp + tn + fn
        return (tp + tn) / total if total > 0 else 0.0

    @staticmethod
    def precision(tp: int, fp: int) -> float:
        """Positive Predictive Value (Creditworthy Approval Precision)."""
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
        """Balanced Accuracy = 0.5 * (TPR + TNR)"""
        tpr = ClassificationMetrics.recall(tp, fn)
        tnr = ClassificationMetrics.specificity(tn, fp)
        return 0.5 * (tpr + tnr)

    @staticmethod
    def f1_score(tp: int, fp: int, tn: int, fn: int) -> float:
        """F1 Score = 2 * (Precision * Recall) / (Precision + Recall)"""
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

    @staticmethod
    def apply_threshold(
        y_scores: Sequence[float],
        threshold: float,
        positive_label: Any = 1,
        negative_label: Any = 0,
    ) -> List[Any]:
        """Converts positive-class probability scores into binary predictions using cutoff >= threshold."""
        return [positive_label if s >= threshold else negative_label for s in y_scores]

    @staticmethod
    def roc_curve(
        y_true: Sequence[Any],
        y_scores: Sequence[float],
        positive_label: Any = 1,
    ) -> List[Tuple[float, float, float]]:
        """
        Computes exact ROC curve coordinates (FPR, TPR, threshold) sorted by descending score,
        handling tied predicted probabilities cleanly.
        """
        if len(y_true) != len(y_scores):
            raise ValueError("y_true and y_scores must have equal length.")

        total_pos = sum(1 for y in y_true if y == positive_label)
        total_neg = len(y_true) - total_pos
        if total_pos == 0 or total_neg == 0:
            return [(0.0, 0.0, float("inf")), (1.0, 1.0, float("-inf"))]

        paired = sorted(
            zip(y_scores, [1 if y == positive_label else 0 for y in y_true]),
            key=lambda x: x[0],
            reverse=True,
        )

        points: List[Tuple[float, float, float]] = [(0.0, 0.0, float("inf"))]
        tp = 0
        fp = 0
        idx = 0
        n = len(paired)

        while idx < n:
            thresh = paired[idx][0]
            while idx < n and math.isclose(paired[idx][0], thresh, rel_tol=1e-12, abs_tol=1e-12):
                if paired[idx][1] == 1:
                    tp += 1
                else:
                    fp += 1
                idx += 1
            points.append((fp / total_neg, tp / total_pos, thresh))

        if points[-1][0] < 1.0 or points[-1][1] < 1.0:
            points.append((1.0, 1.0, float("-inf")))

        return points

    @staticmethod
    def roc_auc(
        y_true: Sequence[Any],
        y_scores: Sequence[float],
        positive_label: Any = 1,
    ) -> float:
        """Computes Area Under the ROC Curve (AUC) via trapezoidal integration."""
        points = ClassificationMetrics.roc_curve(y_true, y_scores, positive_label=positive_label)
        auc = 0.0
        for i in range(1, len(points)):
            x0, y0, _ = points[i - 1]
            x1, y1, _ = points[i]
            auc += (x1 - x0) * 0.5 * (y0 + y1)
        return auc

    @classmethod
    def evaluate(
        cls,
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
        y_scores: Optional[Sequence[float]] = None,
        positive_label: Any = 1,
        cost_fp: float = 1.0,
        cost_fn: float = 5.0,
    ) -> Dict[str, Any]:
        """Computes the complete credit scoring metric dictionary for a prediction set."""
        tp, fp, tn, fn = cls.confusion_matrix(y_true, y_pred, positive_label=positive_label)
        n = len(y_true)
        total_cost, mean_cost = cls.asymmetric_cost(fp, fn, n, cost_fp=cost_fp, cost_fn=cost_fn)
        scores = list(y_scores) if y_scores is not None else [1.0 if p == positive_label else 0.0 for p in y_pred]
        auc = cls.roc_auc(y_true, scores, positive_label=positive_label)

        return {
            "n_samples": n,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": cls.accuracy(tp, fp, tn, fn),
            "balanced_accuracy": cls.balanced_accuracy(tp, fp, tn, fn),
            "precision": cls.precision(tp, fp),
            "recall": cls.recall(tp, fn),
            "specificity": cls.specificity(tn, fp),
            "f1": cls.f1_score(tp, fp, tn, fn),
            "roc_auc": auc,
            "total_cost": total_cost,
            "mean_cost": mean_cost,
        }
