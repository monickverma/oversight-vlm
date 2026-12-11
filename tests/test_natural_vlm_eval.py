"""Deterministic CPU unit, regression, and artifact-integrity tests for natural_vlm_eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
from PIL import Image

from oversight_vlm.evals.natural_vlm_eval import (
    DEFAULT_MODEL_ID,
    NATURAL_REGIMES,
    apply_photographic_degradation,
    compute_image_sharpness,
    evaluate_natural_vlm_splits,
    verify_natural_split_disjointness,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_vlm_split(seed: int, n_clean: int = 40, n_deg: int = 20, n_ood: int = 20) -> Dict[str, np.ndarray]:
    """Build deterministic realistic VLM telemetry matching extract_dual_uncertainty_natural schema."""
    rng = np.random.default_rng(seed)
    n_classes = 10
    n_total = n_clean + n_deg + n_ood

    regimes = np.array(
        ["clean"] * n_clean + ["degraded_occluded"] * n_deg + ["unsolvable_ood"] * n_ood
    )
    sample_ids = np.array([f"s{seed}_{i:04d}" for i in range(n_total)])
    y_true = np.concatenate(
        [
            rng.integers(0, n_classes, size=n_clean),
            rng.integers(0, n_classes, size=n_deg),
            np.full(n_ood, -1, dtype=np.int64),
        ]
    )
    is_vis = (regimes != "degraded_occluded").astype(np.float64)
    is_ans = (regimes != "unsolvable_ood").astype(np.float64)

    # Overconfident logits (scale ~ 6.0) so TemperatureScaler meaningfully reduces NLL
    logits = rng.normal(0.0, 1.2, size=(n_total, n_classes))
    for i in range(n_total):
        if regimes[i] == "clean":
            if rng.random() < 0.78:
                logits[i, y_true[i]] += 4.5
            else:
                logits[i, (y_true[i] + 1) % n_classes] += 3.5
        elif regimes[i] == "degraded_occluded":
            if rng.random() < 0.35:
                logits[i, y_true[i]] += 2.8
            else:
                logits[i, (y_true[i] + 1) % n_classes] += 3.2
        else:
            logits[i, rng.integers(0, n_classes)] += 2.5

    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1).astype(np.int64)
    max_prob = probs.max(axis=1)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)
    is_correct = ((preds == y_true) & (is_ans > 0.5)).astype(np.float64)

    max_cos = np.where(is_ans > 0.5, rng.normal(0.32, 0.03, n_total), rng.normal(0.21, 0.03, n_total))
    cos_margin = np.where(is_correct > 0.5, rng.normal(0.04, 0.015, n_total), rng.normal(0.015, 0.01, n_total))
    energy = np.log(np.sum(np.exp(shifted), axis=1)) + logits.max(axis=1)
    u_vis_ve = np.where(is_vis > 0.5, rng.normal(0.03, 0.01, n_total), rng.normal(0.11, 0.02, n_total))
    u_vcd_kl = np.where(is_vis > 0.5, rng.normal(0.08, 0.03, n_total), rng.normal(0.35, 0.08, n_total))
    u_safe_gap = np.where(is_ans > 0.5, rng.normal(1.6, 0.3, n_total), rng.normal(0.6, 0.25, n_total))
    sharpness = np.where(is_vis > 0.5, rng.normal(0.020, 0.005, n_total), rng.normal(0.002, 0.0008, n_total))

    return {
        "sample_ids": sample_ids,
        "regimes": regimes,
        "y_true": y_true,
        "preds": preds,
        "logits": logits,
        "raw_probs": probs,
        "max_prob": max_prob,
        "logit_entropy": entropy,
        "max_cos_sim": max_cos,
        "cos_sim_margin": cos_margin,
        "energy": energy,
        "u_visual_ve": u_vis_ve,
        "u_vcd_kl": u_vcd_kl,
        "u_safe_gap": u_safe_gap,
        "img_sharpness": np.clip(sharpness, 1e-5, None),
        "is_visually_reliable": is_vis,
        "is_answerable": is_ans,
        "is_correct": is_correct,
    }


def test_photographic_degradation_deterministic_and_reduces_sharpness() -> None:
    # Create a high-frequency checkerboard natural-sized RGB image
    yy, xx = np.mgrid[0:256, 0:256]
    pattern = (((xx // 8) + (yy // 8)) % 2 * 220 + 20).astype(np.uint8)
    rgb = np.stack([pattern, np.roll(pattern, 4, axis=0), np.roll(pattern, 4, axis=1)], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")

    deg1 = apply_photographic_degradation(img, seed=123)
    deg2 = apply_photographic_degradation(img, seed=123)
    assert deg1.size == img.size
    assert np.array_equal(np.asarray(deg1), np.asarray(deg2))

    sharp_clean = compute_image_sharpness(img)
    sharp_deg = compute_image_sharpness(deg1)
    assert sharp_deg < sharp_clean * 0.25


def test_natural_split_disjointness_enforced() -> None:
    digest = verify_natural_split_disjointness(["a1", "a2"], ["b1", "b2"], ["c1", "c2"])
    assert len(digest) == 16

    with pytest.raises(ValueError, match="Duplicate sample IDs"):
        verify_natural_split_disjointness(["a1", "a1"], ["b1"], ["c1"])

    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_natural_split_disjointness(["a1", "a2"], ["b1", "a2"], ["c1", "c2"])


def test_evaluate_natural_vlm_splits_pipeline_zero_leakage() -> None:
    cal = _make_synthetic_vlm_split(seed=101)
    val = _make_synthetic_vlm_split(seed=202)
    test = _make_synthetic_vlm_split(seed=303)

    res = evaluate_natural_vlm_splits(cal, val, test, n_bootstrap=100, seed=42)

    # Temperature scaling reduces val NLL on overconfident logits
    ts = res["temperature_scaling"]
    assert ts["t_opt"] > 0.05
    assert ts["val_nll_after"] <= ts["val_nll_before"]

    # SplitConformalLAC produces valid coverage and set sizes
    cp = res["conformal_lac"]["temp_scaled_softmax"]
    assert 0.0 <= cp["empirical_coverage"] <= 1.0
    assert 1.0 <= cp["avg_set_size"] <= 10.0

    # Decoupled detection probes separate degraded and OOD regimes
    dd = res["decoupled_detection"]
    assert dd["visual_reliability_auroc"] > 0.90
    assert dd["answerability_ood_auroc"] > 0.90

    # 4-way AgentX routing counts sum exactly to N_test
    ar = res["agentx_routing"]
    assert sum(ar["decision_counts"].values()) == len(test["is_correct"])
    for reg in NATURAL_REGIMES:
        assert reg in ar["per_regime_routing"]

    # Paired bootstrap CI has valid bounds
    boot = res["paired_bootstrap_95ci"]
    for m in ("raw_softmax", "temp_scaled_softmax", "oversight_vlm"):
        entry = boot["methods"][m]["auroc"]
        assert entry["ci_low"] <= entry["point"] <= entry["ci_high"]


def test_natural_vlm_eval_artifact_integrity() -> None:
    artifact_path = PROJECT_ROOT / "artifacts" / "natural_vlm_eval.json"
    assert artifact_path.exists(), "Expected real CPU artifact artifacts/natural_vlm_eval.json"

    data = json.loads(artifact_path.read_text(encoding="utf-8"))
    meta = data["meta"]
    assert meta["model_id"] == DEFAULT_MODEL_ID
    assert meta["model_params"] == 23_446_017
    assert meta["device"] == "cpu"
    assert len(meta["split_disjoint_digest"]) == 16
    assert meta["splits"]["test"] == 240
    assert len(meta["honest_limitations"]) >= 3

    # Verify all headline numeric values are finite (no NaN/Inf)
    def _assert_finite(obj: object) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float found: {obj}"
        elif isinstance(obj, dict):
            for v in obj.values():
                _assert_finite(v)
        elif isinstance(obj, list):
            for v in obj:
                _assert_finite(v)

    _assert_finite(data)

    # Verify routing counts sum to total test samples
    n_test = data["all_regime_metrics"]["n_test_total"]
    assert n_test == 240
    assert sum(data["agentx_routing"]["decision_counts"].values()) == n_test
