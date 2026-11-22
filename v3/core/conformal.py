"""Finite-sample false-reject guarantee threshold via split conformal prediction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


class ConformalError(ValueError):
    """Raised when conformal prediction parameters or input data are invalid."""


@dataclass(frozen=True)
class ConformalResult:
    """Result of conformal threshold computation."""

    threshold: float | None
    status: str
    n: int
    k: int
    alpha: float


def conformal_threshold(
    normal_scores: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> ConformalResult:
    """Compute the finite-sample distribution-free conformal threshold.

    Let n = count of calibration normal scores, and k = ceil((n + 1) * (1 - alpha)).
    The conformal threshold is the k-th smallest score (1-indexed).
    If k > n, calibration normals are insufficient for the requested alpha, returning
    status='insufficient_calibration_normals' and threshold=None. Never falls back silently.

    Args:
        normal_scores: 1D collection of calibration normal anomaly scores.
        alpha: Target false-reject rate strictly in (0, 1).

    Returns:
        ConformalResult dataclass with threshold, status, n, k, and alpha.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ConformalError(f"alpha must be strictly between 0 and 1, got {alpha}")

    arr = np.asarray(normal_scores, dtype=np.float64).ravel()
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ConformalError("normal_scores contains NaN or infinite values")

    n = int(arr.size)
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))

    # Finite-sample guarantee requires k <= n
    if k > n or n == 0:
        return ConformalResult(
            threshold=None,
            status="insufficient_calibration_normals",
            n=n,
            k=k,
            alpha=float(alpha),
        )

    # 1-indexed k-th smallest score corresponds to 0-indexed k-1
    sorted_scores = np.sort(arr)
    threshold = float(sorted_scores[k - 1])

    return ConformalResult(
        threshold=threshold,
        status="valid",
        n=n,
        k=k,
        alpha=float(alpha),
    )
