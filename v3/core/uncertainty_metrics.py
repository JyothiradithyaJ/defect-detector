"""Pure metrics for uncertainty quantification, calibration, and selective classification."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from v3.eval.metrics import expected_calibration_error


class MetricEvaluationError(ValueError):
    """Raised when metric inputs are invalid or inconsistent."""


def brier_score(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> float:
    """Compute Brier score (mean squared error of probability predictions)."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()

    if p.size != y.size or p.size == 0:
        raise MetricEvaluationError(f"Size mismatch or empty: p={p.size}, y={y.size}")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise MetricEvaluationError("probabilities must be bounded in [0.0, 1.0]")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise MetricEvaluationError("labels must be binary in {0, 1}")

    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Compute binary cross-entropy negative log-likelihood (NLL)."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()

    if p.size != y.size or p.size == 0:
        raise MetricEvaluationError(f"Size mismatch or empty: p={p.size}, y={y.size}")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise MetricEvaluationError("labels must be binary in {0, 1}")

    p_clipped = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p_clipped) + (1.0 - y) * np.log(1.0 - p_clipped)))


def risk_coverage_curve(
    errors: Sequence[float] | np.ndarray,
    uncertainties: Sequence[float] | np.ndarray,
    num_points: int = 100,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute risk-coverage curve by selectively retaining instances with lowest uncertainty."""
    err = np.asarray(errors, dtype=np.float64).ravel()
    unc = np.asarray(uncertainties, dtype=np.float64).ravel()

    if err.size != unc.size or err.size == 0:
        raise MetricEvaluationError(f"Size mismatch or empty: errors={err.size}, uncertainties={unc.size}")
    if not (np.all(np.isfinite(err)) and np.all(np.isfinite(unc))):
        raise MetricEvaluationError("Inputs contain NaN or infinite values")

    n = err.size
    order = np.argsort(unc)
    sorted_err = err[order]

    k_vals = np.unique(np.linspace(1, n, min(num_points, n), dtype=int))
    coverages = k_vals / n
    risks = np.array([float(np.mean(sorted_err[:k])) for k in k_vals], dtype=np.float64)

    aurc = float(np.trapezoid(risks, coverages))
    return coverages, risks, aurc


def defect_type_recall_at_frr(
    predicted_types: Sequence[str],
    true_types: Sequence[str],
    is_anomalous: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    false_reject_rate: float = 0.05,
) -> float:
    """Compute recall of correct defect-type classification at the operational false-reject rate."""
    preds = list(predicted_types)
    trues = list(true_types)
    anom = np.asarray(is_anomalous, dtype=np.int64).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()

    if not (len(preds) == len(trues) == anom.size == sc.size):
        raise MetricEvaluationError("Input lengths must match")

    normal_scores = sc[anom == 0]
    anom_indices = np.where(anom == 1)[0]

    if normal_scores.size == 0 or anom_indices.size == 0:
        raise MetricEvaluationError("Both normal and anomalous samples required")

    tau = float(np.percentile(normal_scores, 100.0 * (1.0 - false_reject_rate)))
    correct_flagged = sum(1 for idx in anom_indices if sc[idx] >= tau and preds[idx] == trues[idx])
    return float(correct_flagged / anom_indices.size)


def uncertainty_error_auroc(
    errors: Sequence[float] | Sequence[bool] | np.ndarray,
    uncertainties: Sequence[float] | np.ndarray,
) -> float:
    """Compute AUROC of uncertainty scores discriminating prediction errors from correct predictions."""
    e = np.asarray(errors, dtype=np.int64).ravel()
    u = np.asarray(uncertainties, dtype=np.float64).ravel()

    if e.size != u.size or e.size == 0:
        raise MetricEvaluationError("Input arrays must be non-empty and matching size")

    unique_classes = set(np.unique(e))
    if unique_classes != {0, 1}:
        return 0.5

    return float(roc_auc_score(e, u))


def empirical_false_reject_rate(
    normal_scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Compute empirical false-reject rate: fraction of normal samples scored >= threshold."""
    arr = np.asarray(normal_scores, dtype=np.float64).ravel()
    if arr.size == 0:
        raise MetricEvaluationError("normal_scores cannot be empty")
    return float(np.mean(arr >= threshold))


def defect_type_top1_accuracy(
    true_types: Sequence[str],
    predicted_types: Sequence[str],
    detected_mask: Sequence[bool] | np.ndarray | None = None,
) -> float:
    """Compute top-1 classification accuracy among detected anomalous samples."""
    trues = list(true_types)
    preds = list(predicted_types)
    if len(trues) != len(preds):
        raise MetricEvaluationError("true_types and predicted_types length mismatch")
    if len(trues) == 0:
        return 0.0

    if detected_mask is None:
        mask = np.ones(len(trues), dtype=bool)
    else:
        mask = np.asarray(detected_mask, dtype=bool).ravel()
        if mask.size != len(trues):
            raise MetricEvaluationError("detected_mask length mismatch")

    n_eval = int(mask.sum())
    if n_eval == 0:
        return 0.0

    correct = sum(1 for t, p, m in zip(trues, preds, mask, strict=True) if m and t == p)
    return float(correct / n_eval)


def review_rate(verdicts: Sequence[str]) -> float:
    """Compute fraction of samples resulting in a REVIEW verdict."""
    v_list = list(verdicts)
    if not v_list:
        return 0.0
    return float(sum(1 for v in v_list if str(v) == "REVIEW") / len(v_list))


def reliability_diagram_bins(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    num_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute reliability diagram bins (count, mean predicted prob, empirical positive rate)."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()

    if p.size != y.size or p.size == 0:
        raise MetricEvaluationError("Size mismatch or empty arrays")

    boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    bins_data: list[dict[str, Any]] = []

    for idx, (lower, upper) in enumerate(pairwise(boundaries)):
        in_bin = (p >= lower) & (p <= upper) if upper == 1.0 else (p >= lower) & (p < upper)
        count = int(in_bin.sum())
        p_mean = float(p[in_bin].mean()) if count > 0 else 0.0
        pos_rate = float(y[in_bin].mean()) if count > 0 else 0.0

        bins_data.append({
            "bin": idx + 1,
            "lower": float(lower),
            "upper": float(upper),
            "count": count,
            "mean_prob": p_mean,
            "empirical_rate": pos_rate,
        })

    return bins_data


def spearman_correlation(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> float:
    """Compute Spearman rank correlation coefficient between two numeric sequences."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size or x_arr.size < 2:
        return 0.0
    res = spearmanr(x_arr, y_arr)
    stat = getattr(res, "statistic", res.correlation)
    val = float(stat) if np.isfinite(stat) else 0.0
    return 1.0 if abs(val - 1.0) < 1e-12 else (-1.0 if abs(val + 1.0) < 1e-12 else val)
