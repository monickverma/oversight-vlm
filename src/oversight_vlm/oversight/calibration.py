"""
Post-Hoc Calibration (Temperature Scaling) & Paired Bootstrap 95% Confidence Intervals.

Implements:
  1. TemperatureScaler: 1-parameter scalar T > 0 fitted strictly on `val` logits by
     minimizing negative log-likelihood (cross-entropy) via deterministic bounded scalar
     optimization (scipy.optimize.minimize_scalar).
  2. paired_bootstrap_ci: Deterministic paired bootstrap (B=1000, seed=42) over held-out
     test indices producing 95% percentile CIs for per-method metrics and paired deltas.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from oversight_vlm.models.oversight_head import compute_ece, compute_risk_coverage_curve
from oversight_vlm.oversight.headroom_router import HeadroomConfig, evaluate_headroom_at_rate


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


class TemperatureScaler:
    """Deterministic 1-parameter temperature scaling fitted strictly on validation logits."""

    def __init__(self, init_temperature: float = 1.0):
        self.temperature: float = float(init_temperature)

    def nll(
        self,
        logits: np.ndarray,
        y_true: np.ndarray,
        temperature: Optional[float] = None,
    ) -> float:
        t = self.temperature if temperature is None else float(temperature)
        scaled = np.asarray(logits, dtype=np.float64) / max(t, 1e-6)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        n = len(y_true)
        return float(-np.mean(log_probs[np.arange(n), np.asarray(y_true, dtype=np.int64)]))

    def fit(self, val_logits: np.ndarray, val_y_true: np.ndarray) -> float:
        """Optimize T > 0 minimizing cross-entropy NLL on validation logits."""
        logits_arr = np.asarray(val_logits, dtype=np.float64)
        y_arr = np.asarray(val_y_true, dtype=np.int64)
        if len(y_arr) == 0:
            raise ValueError("Validation split cannot be empty for temperature scaling.")

        res = minimize_scalar(
            lambda t: self.nll(logits_arr, y_arr, temperature=t),
            bounds=(0.05, 10.0),
            method="bounded",
            options={"xatol": 1e-5},
        )
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-6)
        return _stable_softmax(scaled)


def _ci_summary(point: float, samples: np.ndarray) -> Dict[str, object]:
    lo = float(np.percentile(samples, 2.5))
    hi = float(np.percentile(samples, 97.5))
    return {
        "point": round(float(point), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def _delta_summary(point: float, samples: np.ndarray) -> Dict[str, object]:
    lo = float(np.percentile(samples, 2.5))
    hi = float(np.percentile(samples, 97.5))
    return {
        "point": round(float(point), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "zero_in_ci": bool(lo <= 0.0 <= hi),
    }


def paired_bootstrap_ci(
    is_correct: np.ndarray,
    raw_conf: np.ndarray,
    temp_conf: np.ndarray,
    oversight_conf: np.ndarray,
    val_selected_rates: Dict[str, float],
    hr_cfg: HeadroomConfig,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Compute deterministic paired bootstrap 95% percentile CIs (B=1000, seed=42) on held-out test.
    Evaluates:
      - Per-method metrics: raw_softmax, temp_scaled_softmax, oversight_vlm
      - Paired deltas: oversight_vlm - raw_softmax, oversight_vlm - temp_scaled_softmax
    Across AUROC, ECE, AURC, and val-selected Headroom realized safety (with frozen r*_val).
    """
    y = np.asarray(is_correct, dtype=np.float64)
    methods = {
        "raw_softmax": np.asarray(raw_conf, dtype=np.float64),
        "temp_scaled_softmax": np.asarray(temp_conf, dtype=np.float64),
        "oversight_vlm": np.asarray(oversight_conf, dtype=np.float64),
    }
    n = len(y)
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on an empty test array.")

    def _eval_one(conf: np.ndarray, y_arr: np.ndarray, r_star: float) -> Dict[str, float]:
        auroc = _safe_auroc(y_arr, conf)
        ece = compute_ece(conf, y_arr)
        _, _, aurc = compute_risk_coverage_curve(conf, y_arr)
        hr_safety = evaluate_headroom_at_rate(1.0 - conf, y_arr, r_star, hr_cfg)["realized_safety"]
        return {
            "auroc": auroc,
            "ece": ece,
            "aurc": aurc,
            "headroom_safety": float(hr_safety),
        }

    point_metrics: Dict[str, Dict[str, float]] = {
        m: _eval_one(conf, y, float(val_selected_rates[m])) for m, conf in methods.items()
    }

    metric_names = ("auroc", "ece", "aurc", "headroom_safety")
    boot_vals: Dict[str, Dict[str, np.ndarray]] = {
        m: {k: np.empty(n_bootstrap, dtype=np.float64) for k in metric_names} for m in methods
    }

    rng = np.random.default_rng(seed)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y[idx]
        for m, conf in methods.items():
            res = _eval_one(conf[idx], y_b, float(val_selected_rates[m]))
            for k in metric_names:
                boot_vals[m][k][b] = res[k]

    per_method: Dict[str, Dict[str, object]] = {}
    for m in methods:
        per_method[m] = {
            k: _ci_summary(point_metrics[m][k], boot_vals[m][k]) for k in metric_names
        }

    paired_deltas: Dict[str, Dict[str, object]] = {}
    for baseline in ("raw_softmax", "temp_scaled_softmax"):
        key = f"oversight_vlm_minus_{baseline}"
        paired_deltas[key] = {}
        for k in metric_names:
            pt_delta = point_metrics["oversight_vlm"][k] - point_metrics[baseline][k]
            boot_delta = boot_vals["oversight_vlm"][k] - boot_vals[baseline][k]
            paired_deltas[key][k] = _delta_summary(pt_delta, boot_delta)

    return {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_test": int(n),
        "methods": per_method,
        "paired_deltas": paired_deltas,
    }
