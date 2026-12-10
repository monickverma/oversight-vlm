"""
Headroom Fatigue-Aware Human Oversight Router for AgentX.

Implements the core decision-theoretic insight from:
  - Oversight Has a Capacity: Calibrating Agent Guards to a Subjective, Fatiguing Human
    (Emre Turan, arXiv:2606.08919, June 2026)

Key Principle:
  Realized system safety follows an INVERTED-U curve with respect to escalation rate.
  - Escalating too little leaves silent VLM hallucinations unreviewed.
  - Escalating too much exceeds human attention capacity C_human, triggering alert
    fatigue & rubber-stamping so human review accuracy collapses toward guessing.

Routes every multimodal sample into 4 actionable AgentX oversight decisions:
  1. AUTO_ACT            : High visual reliability + high answerability + high calibrated correctness
  2. REQUEST_BETTER_VIEW : Low visual reliability (blur/fog/occlusion) -> ask for clearer crop/frame
  3. ABSTAIN             : Low answerability (IVQD image-question mismatch) -> refuse cleanly
  4. ESCALATE_TO_HUMAN   : Visually legible but uncertain/contradictory -> route to human within budget
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class HeadroomConfig:
    human_capacity: float = 0.22  # Max fraction of traffic human reviewers can review cleanly
    human_base_accuracy: float = 0.93  # Fresh human reviewer accuracy (accounts for Fleiss kappa subjectivity)
    human_fatigued_accuracy: float = 0.56  # Rubber-stamping accuracy under heavy alert overload
    fatigue_steepness: float = 11.0  # Sigmoid transition sharpness beyond human_capacity
    false_auto_penalty: float = 1.0  # Utility penalty for unflagged autonomous hallucination
    escalation_cost: float = 0.08  # Operational latency/cost per human escalation


def human_review_accuracy(escalation_rate: float, cfg: HeadroomConfig) -> float:
    """Endogenous human reviewer accuracy decaying smoothly once escalation_rate > human_capacity."""
    overload = escalation_rate - cfg.human_capacity
    fatigue_factor = 1.0 / (1.0 + np.exp(-cfg.fatigue_steepness * overload))
    return float(
        cfg.human_base_accuracy - (cfg.human_base_accuracy - cfg.human_fatigued_accuracy) * fatigue_factor
    )


def sweep_headroom_curve(
    risk_score: np.ndarray,
    model_correct: np.ndarray,
    cfg: HeadroomConfig,
    num_points: int = 26,
) -> Dict[str, object]:
    """
    Sweep escalation budget from 0% to 100%, computing:
      - realized_safety: fraction of all queries resolved correctly (autonomous + fatiguing human review)
      - human_accuracy: reviewer accuracy at that load
      - net_utility: realized_safety - escalation_cost * escalation_rate
    """
    n = len(model_correct)
    order = np.argsort(-risk_score)  # highest risk escalated first
    sorted_correct = model_correct[order].astype(np.float64)

    rates = np.linspace(0.0, 1.0, num_points)
    realized_safety: List[float] = []
    human_accs: List[float] = []
    net_utilities: List[float] = []

    for r in rates:
        k = int(round(r * n))
        h_acc = human_review_accuracy(float(r), cfg)
        auto_correct = float(sorted_correct[k:].sum()) if k < n else 0.0
        # Escalated items are caught/resolved at the load-dependent human reviewer accuracy
        human_resolved = k * h_acc
        safety = (auto_correct + human_resolved) / max(1, n)
        utility = safety - cfg.escalation_cost * float(r)

        realized_safety.append(round(safety, 4))
        human_accs.append(round(h_acc, 4))
        net_utilities.append(round(utility, 4))

    best_idx = int(np.argmax(realized_safety))
    return {
        "escalation_rates": [round(float(x), 4) for x in rates],
        "realized_safety": realized_safety,
        "human_accuracy": human_accs,
        "net_utility": net_utilities,
        "optimal_escalation_rate": round(float(rates[best_idx]), 4),
        "peak_realized_safety": realized_safety[best_idx],
        "zero_oversight_safety": realized_safety[0],
        "full_escalation_safety": realized_safety[-1],
    }


def evaluate_headroom_at_rate(
    risk_score: np.ndarray,
    model_correct: np.ndarray,
    escalation_rate: float,
    cfg: HeadroomConfig,
) -> Dict[str, float]:
    """
    Evaluate Headroom realized safety at a FIXED, pre-selected escalation rate (e.g., r*_val)
    without sweeping or selecting thresholds on the evaluation split.
    """
    n = len(model_correct)
    r = float(np.clip(escalation_rate, 0.0, 1.0))
    order = np.argsort(-risk_score)  # highest risk escalated first
    sorted_correct = model_correct[order].astype(np.float64)

    k = int(round(r * n))
    h_acc = human_review_accuracy(r, cfg)
    auto_correct = float(sorted_correct[k:].sum()) if k < n else 0.0
    human_resolved = k * h_acc
    safety = (auto_correct + human_resolved) / max(1, n)
    utility = safety - cfg.escalation_cost * r
    return {
        "escalation_rate": round(r, 4),
        "escalated_count": int(k),
        "realized_safety": round(float(safety), 4),
        "human_accuracy": round(float(h_acc), 4),
        "net_utility": round(float(utility), 4),
    }


def select_headroom_rate_on_val(
    risk_score_val: np.ndarray,
    model_correct_val: np.ndarray,
    cfg: HeadroomConfig,
    num_points: int = 26,
) -> Dict[str, object]:
    """Select the optimal Headroom escalation rate r*_val strictly on the validation split."""
    val_curve = sweep_headroom_curve(risk_score_val, model_correct_val, cfg, num_points=num_points)
    return {
        "r_star_val": float(val_curve["optimal_escalation_rate"]),
        "val_peak_realized_safety": float(val_curve["peak_realized_safety"]),
        "val_zero_oversight_safety": float(val_curve["zero_oversight_safety"]),
        "val_full_escalation_safety": float(val_curve["full_escalation_safety"]),
    }


def route_agentx_decisions(
    p_visual_reliable: np.ndarray,
    p_answerable: np.ndarray,
    p_correct: np.ndarray,
    escalation_budget: float = 0.22,
    visual_thresh: float = 0.50,
    answerable_thresh: float = 0.50,
    escalate_thresh: float = 0.88,
) -> List[Dict[str, object]]:
    """
    Assign each sample an AgentX 4-way oversight action respecting the Headroom
    human-capacity escalation budget.

    Strict action precedence:
      1. ABSTAIN              (p_answerable < answerable_thresh)
      2. REQUEST_BETTER_VIEW  (p_visual_reliable < visual_thresh)
      3. ESCALATE_TO_HUMAN    (within escalation_budget and p_correct < escalate_thresh)
      4. AUTO_ACT             (otherwise)
    """
    n = len(p_correct)
    decisions: List[str] = ["AUTO_ACT"] * n
    reasons: List[str] = [""] * n

    # Step 1: Hard answerability & perceptual gates (handled automatically without fatiguing humans)
    remaining_indices: List[int] = []
    for i in range(n):
        if p_answerable[i] < answerable_thresh:
            decisions[i] = "ABSTAIN"
            reasons[i] = (
                f"Unsolvable image-question mismatch (p_answerable={p_answerable[i]:.2f} < {answerable_thresh:.2f}). "
                "Refuse cleanly instead of hallucinating."
            )
        elif p_visual_reliable[i] < visual_thresh:
            decisions[i] = "REQUEST_BETTER_VIEW"
            reasons[i] = (
                f"Perceptual degradation detected (p_visual={p_visual_reliable[i]:.2f} < {visual_thresh:.2f}). "
                "Request clearer frame/crop instead of guessing."
            )
        else:
            remaining_indices.append(i)

    # Step 2: Allocate finite human-review capacity to highest reasoning-risk remaining items
    max_human = int(round(escalation_budget * n))
    if remaining_indices and max_human > 0:
        ranked = sorted(remaining_indices, key=lambda idx: float(p_correct[idx]))
        for idx in ranked[:max_human]:
            if p_correct[idx] < escalate_thresh:
                decisions[idx] = "ESCALATE_TO_HUMAN"
                reasons[idx] = (
                    f"Pixels legible (p_visual={p_visual_reliable[idx]:.2f}) but reasoning/prior conflict risk "
                    f"(p_correct={p_correct[idx]:.2f} < {escalate_thresh:.2f}). "
                    f"Routed to human reviewer within {int(escalation_budget * 100)}% capacity."
                )

    for i in range(n):
        if decisions[i] == "AUTO_ACT":
            reasons[i] = (
                f"High visual reliability ({p_visual_reliable[i]:.2f}) & calibrated confidence ({p_correct[i]:.2f}). "
                "Safe for autonomous execution."
            )

    return [{"decision": decisions[i], "reason": reasons[i]} for i in range(n)]


def tune_router_thresholds_on_val(
    p_visual_val: np.ndarray,
    p_answerable_val: np.ndarray,
    p_correct_val: np.ndarray,
    y_visual_val: np.ndarray,
    y_answerable_val: np.ndarray,
    y_correct_val: np.ndarray,
    escalation_budget: float = 0.22,
) -> Dict[str, float]:
    """
    Deterministic grid search for (visual_thresh, answerable_thresh, escalate_thresh)
    strictly on the validation split maximizing routing utility without touching test.
    """
    best_score = -1e9
    best_cfg = {"visual_thresh": 0.50, "answerable_thresh": 0.50, "escalate_thresh": 0.88}

    for v_th in (0.35, 0.45, 0.50, 0.55, 0.65):
        for a_th in (0.35, 0.45, 0.50, 0.55, 0.65):
            for e_th in (0.75, 0.82, 0.88, 0.92):
                routing = route_agentx_decisions(
                    p_visual_reliable=p_visual_val,
                    p_answerable=p_answerable_val,
                    p_correct=p_correct_val,
                    escalation_budget=escalation_budget,
                    visual_thresh=v_th,
                    answerable_thresh=a_th,
                    escalate_thresh=e_th,
                )
                score = 0.0
                for i, r in enumerate(routing):
                    d = r["decision"]
                    ans_ok = bool(y_answerable_val[i] > 0.5)
                    vis_ok = bool(y_visual_val[i] > 0.5)
                    cor = bool(y_correct_val[i] > 0.5)
                    if not ans_ok:
                        score += 1.0 if d == "ABSTAIN" else -1.0
                    elif not vis_ok:
                        score += 1.0 if d == "REQUEST_BETTER_VIEW" else (-0.2 if d == "ESCALATE_TO_HUMAN" else -1.0)
                    else:
                        if d == "AUTO_ACT":
                            score += 1.0 if cor else -1.2
                        elif d == "ESCALATE_TO_HUMAN":
                            score += 0.85 if not cor else 0.15
                        else:
                            score -= 0.8
                if score > best_score:
                    best_score = score
                    best_cfg = {
                        "visual_thresh": float(v_th),
                        "answerable_thresh": float(a_th),
                        "escalate_thresh": float(e_th),
                    }

    best_cfg["val_routing_utility"] = round(float(best_score / max(1, len(p_correct_val))), 4)
    return best_cfg
