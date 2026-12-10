"""
Dual-Uncertainty PyTorch Oversight Head & Split Conformal Prediction (LAC) Baseline.

Implements:
  1. DualUncertaintyOversightHead: Lightweight PyTorch MLP combining intermediate VLM
     hidden states h_mid (Rep2Act, arXiv:2609.32653) with decoupled visual uncertainty
     signals (NeurIPS 2025 arXiv:2510.09008 + VCD + SAFE) to jointly predict:
       - p_visual_reliable: Is the visual evidence legible/unoccluded?
       - p_answerable: Is the query answerable from the image (not IVQD)?
       - p_correct: Calibrated probability that the VLM's prediction is correct.
  2. SplitConformalLAC: Distribution-free finite-sample Split Conformal Prediction
     (Least Ambiguous Set-Valued Classifier) from VLM-Uncertainty-Bench (arXiv:2402.14418).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


SCALAR_FEATURE_KEYS = (
    "max_prob",
    "logit_entropy",
    "u_visual_ve",
    "u_mc_prob_std",
    "u_vcd_kl",
    "u_safe_gap",
    "img_sharpness",
)


class DualUncertaintyOversightHead(nn.Module):
    """
    PyTorch multi-task oversight probe with separate visual-reliability, answerability,
    and correctness calibration heads.
    """

    def __init__(self, hidden_dim: int, num_scalars: int = len(SCALAR_FEATURE_KEYS), proj_dim: int = 64):
        super().__init__()
        self.register_buffer("scalar_mean", torch.zeros(num_scalars))
        self.register_buffer("scalar_std", torch.ones(num_scalars))

        self.hidden_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.scalar_proj = nn.Sequential(
            nn.Linear(num_scalars, 32),
            nn.GELU(),
        )
        fused_dim = proj_dim + 32
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # Decoupled output logits
        self.visual_reliable_head = nn.Linear(64, 1)
        self.answerable_head = nn.Linear(64, 1)
        self.correct_head = nn.Linear(64, 1)

    def fit_scalar_stats(self, scalars: torch.Tensor) -> None:
        mean = scalars.mean(dim=0)
        std = scalars.std(dim=0).clamp(min=1e-5)
        self.scalar_mean.copy_(mean)
        self.scalar_std.copy_(std)

    def forward(self, h_mid: torch.Tensor, scalars: torch.Tensor) -> Dict[str, torch.Tensor]:
        norm_scalars = (scalars - self.scalar_mean) / self.scalar_std
        h_feat = self.hidden_proj(h_mid)
        s_feat = self.scalar_proj(norm_scalars)
        fused = self.shared(torch.cat([h_feat, s_feat], dim=-1))
        return {
            "logit_visual": self.visual_reliable_head(fused).squeeze(-1),
            "logit_answerable": self.answerable_head(fused).squeeze(-1),
            "logit_correct": self.correct_head(fused).squeeze(-1),
        }


def pack_scalar_features(signals: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([signals[k].float() for k in SCALAR_FEATURE_KEYS], dim=-1)


@dataclass
class ConformalResult:
    alpha: float
    q_hat: float
    empirical_coverage: float
    avg_set_size: float
    singleton_rate: float
    uacc: float  # Uncertainty-aware Accuracy: (Acc / SS) * sqrt(|Y|)
    set_sizes: np.ndarray


class SplitConformalLAC:
    """
    Split Conformal Prediction (LAC) for calibrated prediction sets with guaranteed
    finite-sample marginal coverage >= 1 - alpha.
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_hat: float = 0.9

    def calibrate(self, probs: np.ndarray, y_true: np.ndarray) -> float:
        """Compute finite-sample conformal quantile q_hat on held-out calibration split."""
        n = len(y_true)
        if n == 0:
            raise ValueError("Calibration split cannot be empty.")
        true_probs = probs[np.arange(n), y_true]
        scores = 1.0 - true_probs
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self.q_hat

    def evaluate(self, probs: np.ndarray, y_true: np.ndarray) -> ConformalResult:
        """Evaluate coverage, average set size, singleton rate, and UAcc on test split."""
        n, num_classes = probs.shape
        included = (1.0 - probs) <= self.q_hat  # [N, C]
        # Ensure non-empty set if all scores exceed q_hat (standard fallback to argmax)
        empty = included.sum(axis=1) == 0
        if np.any(empty):
            included[empty, probs[empty].argmax(axis=1)] = True

        covered = included[np.arange(n), y_true]
        set_sizes = included.sum(axis=1)
        preds = probs.argmax(axis=1)
        acc = float((preds == y_true).mean())
        avg_ss = float(set_sizes.mean())
        uacc = float((acc / max(avg_ss, 1e-6)) * np.sqrt(num_classes))

        return ConformalResult(
            alpha=self.alpha,
            q_hat=self.q_hat,
            empirical_coverage=float(covered.mean()),
            avg_set_size=avg_ss,
            singleton_rate=float((set_sizes == 1).mean()),
            uacc=uacc,
            set_sizes=set_sizes,
        )


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width confidence bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            bin_acc = float(targets[mask].mean())
            bin_conf = float(probs[mask].mean())
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_risk_coverage_curve(
    confidence: np.ndarray,
    is_correct: np.ndarray,
    num_points: int = 21,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute selective risk vs. coverage curve and Area Under Risk-Coverage (AURC)."""
    order = np.argsort(-confidence)  # most confident first
    sorted_correct = is_correct[order]
    n = len(sorted_correct)
    coverages = np.linspace(0.1, 1.0, num_points)
    risks = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        risk = 1.0 - float(sorted_correct[:k].mean())
        risks.append(risk)
    risks_arr = np.asarray(risks, dtype=np.float64)
    aurc = float(np.trapezoid(risks_arr, coverages) / (coverages[-1] - coverages[0]))
    return coverages, risks_arr, aurc
