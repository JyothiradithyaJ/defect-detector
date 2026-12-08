"""Pure functions for label-free uncertainty signals and calibration normal scaling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class UncertaintyError(ValueError):
    """Base error for uncertainty computations."""


class UncertaintyInputError(UncertaintyError):
    """Raised when input arrays have invalid shapes, non-finite values, or insufficient samples."""


class UncertaintyNotFittedError(UncertaintyError, RuntimeError):
    """Raised when an operation is attempted on an unfitted UncertaintyScaler."""


def _check_finite_1d(arr_like: Any, name: str, min_size: int = 1) -> np.ndarray:
    """Validate that input is a 1D finite numpy float array with at least min_size elements."""
    if isinstance(arr_like, (bool, int, float, str)):
        raise UncertaintyInputError(f"{name} must be a 1D sequence or ndarray, got {type(arr_like).__name__}")
    arr = np.asarray(arr_like, dtype=np.float64)
    if arr.ndim != 1:
        raise UncertaintyInputError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size < min_size:
        if min_size >= 2:
            raise UncertaintyInputError(f"{name} requires A >= {min_size} samples, got A={arr.size}")
        raise UncertaintyInputError(f"{name} cannot be empty")
    if not np.all(np.isfinite(arr)):
        raise UncertaintyInputError(f"{name} contains NaN or infinite values")
    return arr


def prompt_dispersion(p_defect_per_phrase: np.ndarray | Sequence[float]) -> float:
    """Compute standard deviation of per-phrase defect probabilities.

    Args:
        p_defect_per_phrase: 1D array of per-phrase probabilities of shape (Nd,).

    Returns:
        float: Standard deviation of probabilities across phrases.
    """
    arr = _check_finite_1d(p_defect_per_phrase, "p_defect_per_phrase", min_size=1)
    if arr.size == 1:
        return 0.0
    return float(np.std(arr))


def augmentation_dispersion(scores: np.ndarray | Sequence[float]) -> float:
    """Compute standard deviation of image anomaly scores across photometric augmentations.

    Args:
        scores: 1D array of anomaly scores across A >= 2 augmentations.

    Returns:
        float: Standard deviation across augmentations.
    """
    arr = _check_finite_1d(scores, "scores", min_size=2)
    return float(np.std(arr))


def branch_disagreement(z_dino: float, z_clip: float) -> float:
    """Compute absolute difference between robust-normalised DINO and CLIP scores.

    Args:
        z_dino: Robust-normalised DINO score.
        z_clip: Robust-normalised CLIP score.

    Returns:
        float: abs(z_dino - z_clip).
    """
    if isinstance(z_dino, bool) or not isinstance(z_dino, (int, float, np.floating)):
        raise UncertaintyInputError(f"z_dino must be numeric, got {type(z_dino).__name__}: {z_dino!r}")
    if isinstance(z_clip, bool) or not isinstance(z_clip, (int, float, np.floating)):
        raise UncertaintyInputError(f"z_clip must be numeric, got {type(z_clip).__name__}: {z_clip!r}")

    d_val, c_val = float(z_dino), float(z_clip)
    if not (np.isfinite(d_val) and np.isfinite(c_val)):
        raise UncertaintyInputError(f"Scores must be finite, got z_dino={d_val}, z_clip={c_val}")

    return float(abs(d_val - c_val))


@dataclass
class UncertaintyScaler:
    """Scales raw uncertainty signals to [0, 1] using statistics fitted on calibration NORMAL data only.

    Invariant 9.4: Must be fitted strictly on disjoint normal calibration samples.
    """

    min_spread: float = 1e-6
    fitted: bool = False
    _bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    def fit(self, signals: dict[str, Sequence[float]] | np.ndarray) -> UncertaintyScaler:
        """Fit min-max scaling parameters on calibration normal signals.

        Args:
            signals: Either a dict mapping signal names to normal calibration samples,
                     or a 2D ndarray of shape (N, S).
        """
        self._bounds.clear()

        if isinstance(signals, dict):
            if not signals:
                raise UncertaintyInputError("Signals dictionary for fitting cannot be empty")
            for name, vals in signals.items():
                arr = _check_finite_1d(vals, f"signals['{name}']")
                lo = float(np.min(arr))
                hi = float(np.max(arr))
                self._bounds[name] = (lo, hi)
        else:
            arr_2d = np.asarray(signals, dtype=np.float64)
            if arr_2d.ndim != 2:
                raise UncertaintyInputError(f"signals array must be 2D of shape (N, S), got {arr_2d.shape}")
            if arr_2d.shape[0] < 1 or arr_2d.shape[1] < 1:
                raise UncertaintyInputError("signals array cannot be empty")
            if not np.all(np.isfinite(arr_2d)):
                raise UncertaintyInputError("signals array contains non-finite values")
            for j in range(arr_2d.shape[1]):
                col = arr_2d[:, j]
                self._bounds[str(j)] = (float(np.min(col)), float(np.max(col)))

        self.fitted = True
        return self

    def transform_scalar(self, raw_value: float, signal_key: str | int = "0") -> float:
        """Map a single raw uncertainty value to [0, 1], clipping values above the fit maximum to 1.0."""
        if not self.fitted:
            raise UncertaintyNotFittedError("UncertaintyScaler must be fitted before calling transform_scalar")

        key = str(signal_key)
        if key not in self._bounds:
            raise UncertaintyInputError(f"Unknown signal key '{key}'. Fitted keys: {sorted(self._bounds.keys())}")

        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, np.floating)):
            raise UncertaintyInputError(f"raw_value must be numeric, got {type(raw_value).__name__}: {raw_value!r}")
        val = float(raw_value)
        if not np.isfinite(val):
            raise UncertaintyInputError(f"raw_value must be finite, got {val}")

        lo, hi = self._bounds[key]
        spread = max(hi - lo, self.min_spread)
        scaled = (val - lo) / spread
        return float(np.clip(scaled, 0.0, 1.0))

    def transform(self, raw_signals: dict[str, float] | Sequence[float]) -> dict[str, float] | list[float]:
        """Transform a collection of raw signals into calibrated [0, 1] range."""
        if not self.fitted:
            raise UncertaintyNotFittedError("UncertaintyScaler must be fitted before calling transform")

        if isinstance(raw_signals, dict):
            res_dict: dict[str, float] = {}
            for k, v in raw_signals.items():
                res_dict[k] = self.transform_scalar(v, k)
            return res_dict

        res_list: list[float] = []
        for i, v in enumerate(raw_signals):
            res_list.append(self.transform_scalar(v, str(i)))
        return res_list

    def combine(
        self,
        scaled_signals: dict[str, float] | Sequence[float] | np.ndarray,
        enabled_keys: Sequence[str] | Sequence[int] | None = None,
    ) -> float:
        """Combine scaled signals into a single scalar uncertainty metric via arithmetic mean.

        Args:
            scaled_signals: Dict or sequence of already-scaled signals (in [0, 1]).
            enabled_keys: Optional subset of signal keys/indices to include. If None, all are used.

        Returns:
            float: Arithmetic mean of enabled scaled signals in [0, 1].
        """
        if not self.fitted:
            raise UncertaintyNotFittedError("UncertaintyScaler must be fitted before calling combine")

        values_to_mean: list[float] = []
        if isinstance(scaled_signals, dict):
            keys = [str(k) for k in enabled_keys] if enabled_keys is not None else list(scaled_signals.keys())
            for k in keys:
                if k not in scaled_signals:
                    raise UncertaintyInputError(f"Enabled key '{k}' not found in scaled_signals")
                val = float(scaled_signals[k])
                if not np.isfinite(val):
                    raise UncertaintyInputError(f"Scaled signal for key '{k}' is non-finite: {val}")
                values_to_mean.append(float(np.clip(val, 0.0, 1.0)))
        else:
            arr = np.asarray(scaled_signals, dtype=np.float64).ravel()
            if not np.all(np.isfinite(arr)):
                raise UncertaintyInputError("scaled_signals sequence contains non-finite values")
            if enabled_keys is not None:
                for idx in enabled_keys:
                    i = int(idx)
                    if i < 0 or i >= arr.size:
                        raise UncertaintyInputError(f"Index {i} out of bounds for signal vector of size {arr.size}")
                    values_to_mean.append(float(np.clip(arr[i], 0.0, 1.0)))
            else:
                values_to_mean = [float(np.clip(v, 0.0, 1.0)) for v in arr]

        if not values_to_mean:
            raise UncertaintyInputError("No enabled signals provided to combine")

        return float(np.mean(values_to_mean))
