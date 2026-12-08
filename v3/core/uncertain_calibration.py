"""Uncertainty-aware probability calibration wrapping LogisticCalibrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from v3.core.calibrate import LogisticCalibrator, sigmoid_np


class CalibrationError(ValueError):
    """Raised when calibration data or parameters are invalid."""


def compute_nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-15) -> float:
    """Compute binary cross-entropy negative log-likelihood."""
    p = np.clip(probs, eps, 1.0 - eps)
    y = labels.astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


@dataclass
class UncertainCalibrator:
    """Wraps LogisticCalibrator to scale temperature by uncertainty: T_eff = T * (1 + gamma * u).

    Invariant 9.4: gamma is fitted exclusively on calibration data.
    gamma == 0 reproduces LogisticCalibrator output exactly.
    """

    base: LogisticCalibrator
    gamma: float = 0.0
    is_fitted: bool = False

    def effective_temperature(self, uncertainty: float = 0.0) -> float:
        """Compute effective temperature: T * (1 + gamma * u)."""
        u = float(np.clip(uncertainty, 0.0, 1.0))
        t_base = max(float(self.base.temperature), 1e-6)
        return float(t_base * (1.0 + max(self.gamma, 0.0) * u))

    def predict_proba(self, score: float, uncertainty: float = 0.0) -> float:
        """Convert anomaly score and uncertainty to calibrated probability."""
        t_eff = self.effective_temperature(uncertainty)
        logit = float(score) / max(t_eff, 1e-6) + float(self.base.bias)
        return float(sigmoid_np(logit))

    def fit(
        self,
        scores: list[float] | np.ndarray,
        labels: list[int] | np.ndarray,
        uncertainties: list[float] | np.ndarray,
        bounds: tuple[float, float] = (0.0, 10.0),
    ) -> float:
        """Fit gamma >= 0 by minimising negative log-likelihood (NLL) on calibration data."""
        s = np.asarray(scores, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        u = np.asarray(uncertainties, dtype=np.float64).ravel()

        if s.size != y.size or s.size != u.size:
            raise CalibrationError(f"Size mismatch: scores={s.size}, labels={y.size}, uncertainties={u.size}")
        if s.size == 0 or len(np.unique(y)) < 2:
            self.gamma = 0.0
            self.is_fitted = False
            return self.gamma
        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(y)) and np.all(np.isfinite(u))):
            raise CalibrationError("Calibration arrays contain NaN or infinite values")

        u_clipped = np.clip(u, 0.0, 1.0)
        t_base = max(float(self.base.temperature), 1e-6)
        bias = float(self.base.bias)

        def objective(g: float) -> float:
            g_pos = max(float(g), 0.0)
            t_eff = t_base * (1.0 + g_pos * u_clipped)
            logits = s / np.maximum(t_eff, 1e-6) + bias
            probs = np.asarray(sigmoid_np(logits), dtype=np.float64)
            return compute_nll(probs, y)

        # Baseline NLL at gamma = 0
        nll_baseline = objective(0.0)

        # 1-D bounded scalar optimisation for gamma >= 0
        lo, hi = max(bounds[0], 0.0), max(bounds[1], 0.0)
        res = minimize_scalar(objective, bounds=(lo, hi), method="bounded")

        best_gamma = float(res.x) if (res.success and res.fun <= nll_baseline) else 0.0
        self.gamma = max(best_gamma, 0.0)
        self.is_fitted = True
        return self.gamma
