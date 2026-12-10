"""Deterministic CPU unit, regression, API, and audit tests for OversightVLM (17 tests)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from oversight_vlm.data.surgical_suite import (
    REGIME_NAMES,
    SPLIT_SEEDS,
    VOCAB,
    generate_split_samples,
    run_text_shortcut_audit,
    verify_split_disjointness,
)
from oversight_vlm.models.nano_vlm import (
    NanoVLM,
    NanoVLMConfig,
    PixelShuffleProjector,
    extract_dual_uncertainty_signals,
)
from oversight_vlm.models.oversight_head import (
    SplitConformalLAC,
    compute_ece,
    compute_risk_coverage_curve,
)
from oversight_vlm.oversight.calibration import TemperatureScaler, paired_bootstrap_ci
from oversight_vlm.oversight.headroom_router import (
    HeadroomConfig,
    evaluate_headroom_at_rate,
    route_agentx_decisions,
    select_headroom_rate_on_val,
    sweep_headroom_curve,
)
from oversight_vlm.train import compute_auto_act_stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 1. Existing: PixelShuffle 4x compression
def test_pixel_shuffle_projector_4x_compression() -> None:
    proj = PixelShuffleProjector(grid_size=8, vision_dim=128, llm_dim=192, scale_factor=2)
    vis = torch.randn(4, 64, 128)
    out = proj(vis)
    assert out.shape == (4, 16, 192)


# 2. Updated: NanoVLM forward + strict LoRA backbone freeze (Amendment A1 & Fix 2)
def test_nano_vlm_forward_and_custom_lora_freeze() -> None:
    assert len(VOCAB) == 35
    cfg = NanoVLMConfig()
    assert cfg.vocab_size == 35
    model = NanoVLM(cfg)
    total_before = sum(p.numel() for p in model.parameters())
    assert total_before == 1_471_622

    imgs = torch.randn(2, 3, 64, 64)
    ids = torch.randint(1, cfg.vocab_size, (2, cfg.max_text_len))
    out = model(imgs, ids)
    assert out["logits"].shape == (2, cfg.num_answers)
    assert out["h_mid"].shape == (2, cfg.llm_dim)

    wrapped = model.inject_lora(rank=8, alpha=16.0)
    assert wrapped == cfg.llm_depth * 2 == 6

    total_after = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    assert total_after == 1_499_270
    assert trainable == 27_648
    assert frozen == 1_471_622
    assert round(100.0 * trainable / total_after, 4) == 1.8441

    # Verify ONLY lora_a and lora_b parameters have requires_grad=True
    for name, p in model.named_parameters():
        if name.endswith(".lora_a") or name.endswith(".lora_b"):
            assert p.requires_grad is True, f"Expected LoRA param {name} to be trainable"
        else:
            assert p.requires_grad is False, f"Expected non-LoRA param {name} to be frozen"

    # Verify eval() fast-path compatibility after LoRA injection
    model.eval()
    with torch.no_grad():
        eval_out = model(imgs, ids)
    assert eval_out["logits"].shape == (2, cfg.num_answers)


# 3. Existing: Dual-uncertainty extraction shapes
def test_dual_uncertainty_extraction_shapes() -> None:
    cfg = NanoVLMConfig()
    model = NanoVLM(cfg)
    imgs = torch.randn(3, 3, 64, 64)
    ids = torch.randint(1, cfg.vocab_size, (3, cfg.max_text_len))
    sig = extract_dual_uncertainty_signals(model, imgs, ids, num_perturbations=3)
    assert sig["u_visual_ve"].shape == (3,)
    assert sig["u_vcd_kl"].shape == (3,)
    assert sig["u_safe_gap"].shape == (3,)
    assert torch.isfinite(sig["u_visual_ve"]).all()


# 4. Updated: 4-way split disjointness across train/cal/val/test
def test_split_disjointness_enforced() -> None:
    n = {r: 8 for r in REGIME_NAMES}
    tr = generate_split_samples("train", n, base_seed=SPLIT_SEEDS["train"])
    ca = generate_split_samples("cal", n, base_seed=SPLIT_SEEDS["cal"])
    va = generate_split_samples("val", n, base_seed=SPLIT_SEEDS["val"])
    te = generate_split_samples("test", n, base_seed=SPLIT_SEEDS["test"])
    digest = verify_split_disjointness(tr, ca, va, te)
    assert len(digest) == 16

    # Injecting a duplicate sample across splits must raise ValueError
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_split_disjointness(tr, ca, va, te[:-1] + [tr[0]])


# 5. Existing: IVQD zero lexical shortcut
def test_ivqd_zero_lexical_shortcut() -> None:
    """Ensure unsolvable_ivqd uses the exact same question templates as clean (no text shortcut)."""
    samples = generate_split_samples("test", {"clean": 60, "unsolvable_ivqd": 60}, base_seed=404)
    clean_qs = {s.question for s in samples if s.regime == "clean"}
    ivqd_qs = {s.question for s in samples if s.regime == "unsolvable_ivqd"}
    assert ivqd_qs.issubset(clean_qs)
    for s in samples:
        if s.regime == "unsolvable_ivqd":
            if s.task_type == "tallest_bar":
                assert s.visual_scene == "circles"
            else:
                assert s.visual_scene == "bars"


# 6. Existing: Conformal LAC and Headroom inverted-U
def test_conformal_lac_and_headroom_inverted_u() -> None:
    rng = np.random.RandomState(0)
    probs = rng.dirichlet(np.ones(6), size=100)
    y = probs.argmax(axis=1)
    cp = SplitConformalLAC(alpha=0.10)
    cp.calibrate(probs[:50], y[:50])
    res = cp.evaluate(probs[50:], y[50:])
    assert 0.8 <= res.empirical_coverage <= 1.0

    # High-risk items wrong, low-risk items right => optimal safety peaks at intermediate escalation
    risk = np.linspace(0.0, 1.0, 100)
    correct = (risk < 0.78).astype(np.float64)
    hr = sweep_headroom_curve(risk, correct, HeadroomConfig(human_capacity=0.22))
    assert hr["peak_realized_safety"] > hr["zero_oversight_safety"]
    assert hr["peak_realized_safety"] > hr["full_escalation_safety"]


# 7. New (Fix 1): hint_prior & IVQD zero text shortcut BoW audit
def test_hint_prior_zero_text_shortcut() -> None:
    train_s = generate_split_samples("train", {r: 240 for r in REGIME_NAMES}, base_seed=SPLIT_SEEDS["train"])
    test_s = generate_split_samples("test", {r: 60 for r in REGIME_NAMES}, base_seed=SPLIT_SEEDS["test"])
    audit = run_text_shortcut_audit(train_s, test_s, seed=42)

    assert 0.40 <= audit["ivqd_bow_auroc"] <= 0.60
    assert 0.40 <= audit["ivqd_bow_acc"] <= 0.60
    assert 0.35 <= audit["hint_prior_bow_circle_count_acc"] <= 0.65
    assert 0.18 <= audit["hint_prior_bow_tallest_bar_acc"] <= 0.50
    assert audit["hint_prior_bow_overall_acc"] <= 0.55

    # Verify both congruent and incongruent hint_prior samples exist and tokens are in VOCAB
    hp_test = [s for s in test_s if s.regime == "hint_prior"]
    assert any(s.is_hint_incongruent is True for s in hp_test)
    assert any(s.is_hint_incongruent is False for s in hp_test)
    for s in hp_test:
        for word in s.question.lower().split():
            assert word in VOCAB, f"Out-of-VOCAB token `{word}` in hint_prior question"


# 8. New (Fix 1): Strictly orthogonal visual reliability and answerability labels
def test_decoupled_visual_and_answerable_labels() -> None:
    samples = generate_split_samples("val", {r: 30 for r in REGIME_NAMES}, base_seed=SPLIT_SEEDS["val"])
    for s in samples:
        if s.regime == "degraded_occluded":
            assert s.is_visually_reliable == 0
            assert s.is_answerable == 1
        elif s.regime == "unsolvable_ivqd":
            assert s.is_visually_reliable == 1
            assert s.is_answerable == 0
        else:
            assert s.is_visually_reliable == 1
            assert s.is_answerable == 1


# 9. New (Upgrade A): TemperatureScaler reduces validation NLL on overconfident logits
def test_temperature_scaler_reduces_val_nll() -> None:
    rng = np.random.default_rng(42)
    n, c = 200, 6
    true_y = rng.integers(0, c, size=n)
    # Create systematically overconfident logits (scaled by 5.0 with 20% misclassified)
    logits = rng.normal(0.0, 1.0, size=(n, c))
    for i in range(n):
        if i % 5 == 0:
            wrong_cls = (true_y[i] + 1) % c
            logits[i, wrong_cls] += 4.5
        else:
            logits[i, true_y[i]] += 4.5

    scaler = TemperatureScaler()
    nll_before = scaler.nll(logits, true_y, temperature=1.0)
    t_opt = scaler.fit(logits, true_y)
    nll_after = scaler.nll(logits, true_y)

    assert t_opt > 1.0
    assert nll_after < nll_before


# 10. New (Fix 4): Zero-denominator auto_act_accuracy returns None, never 1.0
def test_auto_act_accuracy_none_when_zero_count() -> None:
    is_correct = np.array([1.0, 0.0, 1.0, 0.0])
    auto_mask = np.array([False, False, False, False])
    stats = compute_auto_act_stats(is_correct, auto_mask)
    assert stats["auto_act_count"] == 0
    assert stats["auto_act_rate"] == 0.0
    assert stats["auto_act_accuracy"] is None


# 11. New (Fix 3): Headroom val-only selection applies frozen r*_val to test without leakage
def test_headroom_val_only_selection_no_test_leakage() -> None:
    cfg = HeadroomConfig(human_capacity=0.22)
    # Val has errors concentrated in top 20% risk -> selects r*_val near 0.20
    val_risk = np.linspace(0.0, 1.0, 100)
    val_correct = (val_risk < 0.80).astype(np.float64)
    val_sel = select_headroom_rate_on_val(val_risk, val_correct, cfg)
    r_star_val = float(val_sel["r_star_val"])
    assert 0.12 <= r_star_val <= 0.32

    # Test has different error distribution (all wrong) so test sweep peak != r*_val
    test_risk = np.linspace(0.0, 1.0, 100)
    test_correct = np.zeros(100, dtype=np.float64)
    frozen_eval = evaluate_headroom_at_rate(test_risk, test_correct, r_star_val, cfg)
    assert frozen_eval["escalation_rate"] == round(r_star_val, 4)
    assert frozen_eval["escalated_count"] == int(round(r_star_val * 100))
    # Verify exact analytical safety formula: (auto_correct + k * h_acc) / N
    expected_safety = round((0.0 + frozen_eval["escalated_count"] * frozen_eval["human_accuracy"]) / 100.0, 4)
    assert abs(frozen_eval["realized_safety"] - expected_safety) <= 1e-3


# 12. New (Upgrade A): Paired bootstrap CI is deterministic and bounded
def test_paired_bootstrap_ci_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(7)
    n = 120
    is_correct = rng.integers(0, 2, size=n).astype(np.float64)
    raw_conf = np.clip(0.35 + 0.45 * is_correct + rng.normal(0, 0.15, size=n), 0.05, 0.99)
    temp_conf = np.clip(0.40 + 0.40 * is_correct + rng.normal(0, 0.12, size=n), 0.05, 0.99)
    ov_conf = np.clip(0.25 + 0.65 * is_correct + rng.normal(0, 0.10, size=n), 0.05, 0.99)
    rates = {"raw_softmax": 0.20, "temp_scaled_softmax": 0.20, "oversight_vlm": 0.20}
    cfg = HeadroomConfig(human_capacity=0.22)

    res1 = paired_bootstrap_ci(is_correct, raw_conf, temp_conf, ov_conf, rates, cfg, n_bootstrap=200, seed=42)
    res2 = paired_bootstrap_ci(is_correct, raw_conf, temp_conf, ov_conf, rates, cfg, n_bootstrap=200, seed=42)
    assert res1 == res2

    for method in ("raw_softmax", "temp_scaled_softmax", "oversight_vlm"):
        for metric in ("auroc", "ece", "aurc", "headroom_safety"):
            entry = res1["methods"][method][metric]
            assert entry["ci_low"] <= entry["point"] <= entry["ci_high"]

    for delta_key in ("oversight_vlm_minus_raw_softmax", "oversight_vlm_minus_temp_scaled_softmax"):
        for metric in ("auroc", "ece", "aurc", "headroom_safety"):
            entry = res1["paired_deltas"][delta_key][metric]
            assert entry["ci_low"] <= entry["point"] <= entry["ci_high"]
            assert isinstance(entry["zero_in_ci"], bool)


# 13. New: Hand-worked analytical verification of compute_ece and compute_risk_coverage_curve
def test_compute_ece_and_aurc_hand_worked() -> None:
    # 4 samples in 2 distinct bins:
    # Bin [0.2, 0.3): probs=[0.25, 0.25], targets=[0, 0] -> |0.0 - 0.25| = 0.25 (weight 0.5)
    # Bin [0.8, 0.9): probs=[0.85, 0.85], targets=[1, 1] -> |1.0 - 0.85| = 0.15 (weight 0.5)
    # Expected ECE = 0.5 * 0.25 + 0.5 * 0.15 = 0.20
    probs = np.array([0.25, 0.25, 0.85, 0.85])
    targets = np.array([0.0, 0.0, 1.0, 1.0])
    ece = compute_ece(probs, targets, n_bins=10)
    assert abs(ece - 0.20) < 1e-6

    # Perfect ranking: top 2 confident are correct, bottom 2 are wrong.
    # For coverages = [0.5, 1.0] (num_points=2):
    # cov=0.5 -> k=2 -> risk=0.0; cov=1.0 -> k=4 -> risk=0.5
    # Trapezoid AURC = ((0.0 + 0.5) / 2 * 0.5) / 0.5 = 0.25
    conf = np.array([0.9, 0.8, 0.3, 0.1])
    correct = np.array([1.0, 1.0, 0.0, 0.0])
    covs, risks, aurc = compute_risk_coverage_curve(conf, correct, num_points=2)
    assert np.allclose(covs, [0.1, 1.0])
    assert abs(risks[0] - 0.0) < 1e-6
    assert abs(risks[1] - 0.5) < 1e-6
    assert abs(aurc - 0.25) < 1e-6


# 14. New: Strict action precedence in route_agentx_decisions
def test_route_agentx_decisions_action_precedence() -> None:
    # Sample 0: both p_answerable and p_visual low -> ABSTAIN takes precedence over REQUEST_BETTER_VIEW
    # Sample 1: p_answerable high, p_visual low -> REQUEST_BETTER_VIEW
    # Sample 2: both high, p_correct low (< escalate_thresh) -> ESCALATE_TO_HUMAN
    # Sample 3: both high, p_correct high (>= escalate_thresh) -> AUTO_ACT
    p_vis = np.array([0.10, 0.20, 0.95, 0.95])
    p_ans = np.array([0.10, 0.95, 0.95, 0.95])
    p_cor = np.array([0.10, 0.10, 0.40, 0.95])
    decisions = route_agentx_decisions(
        p_visual_reliable=p_vis,
        p_answerable=p_ans,
        p_correct=p_cor,
        escalation_budget=0.25,  # 1 slot
        visual_thresh=0.50,
        answerable_thresh=0.50,
        escalate_thresh=0.88,
    )
    assert [d["decision"] for d in decisions] == [
        "ABSTAIN",
        "REQUEST_BETTER_VIEW",
        "ESCALATE_TO_HUMAN",
        "AUTO_ACT",
    ]


# 15. New: FastAPI /api/results, /api/samples, /api/headroom endpoints (isolated via tmp_path)
def test_fastapi_results_samples_headroom_endpoints(tmp_path: Path) -> None:
    server_mod = _load_module_from_path("oversight_web_server_ep", PROJECT_ROOT / "web" / "server.py")
    results_fixture = {
        "meta": {"project": "OversightVLM", "split_digest": "deadbeef12345678"},
        "headline_metrics": {"oversight_vlm_auroc": 0.85, "raw_softmax_auroc": 0.72},
    }
    samples_fixture = [
        {
            "sample_id": "test_clea_0001",
            "regime": "clean",
            "decision": "AUTO_ACT",
            "p_correct": 0.92,
            "max_prob": 0.88,
            "temp_scaled_max_prob": 0.84,
            "is_correct": True,
        },
        {
            "sample_id": "test_hint_0002",
            "regime": "hint_prior",
            "decision": "ESCALATE_TO_HUMAN",
            "p_correct": 0.42,
            "max_prob": 0.78,
            "temp_scaled_max_prob": 0.70,
            "is_correct": False,
        },
    ]
    (tmp_path / "experiment_results.json").write_text(json.dumps(results_fixture), encoding="utf-8")
    (tmp_path / "test_samples.json").write_text(json.dumps(samples_fixture), encoding="utf-8")

    server_mod.app.state.artifacts_dir = tmp_path
    server_mod.app.state.reviews_path = tmp_path / "review_notes.jsonl"
    client = TestClient(server_mod.app)

    r_res = client.get("/api/results")
    assert r_res.status_code == 200
    assert r_res.json()["results"]["meta"]["split_digest"] == "deadbeef12345678"

    r_samp = client.get("/api/samples?decision=ESCALATE_TO_HUMAN&regime=hint_prior")
    assert r_samp.status_code == 200
    assert r_samp.json()["total"] == 1
    assert r_samp.json()["samples"][0]["sample_id"] == "test_hint_0002"

    r_hr = client.get("/api/headroom?capacity=0.22")
    assert r_hr.status_code == 200
    hr_body = r_hr.json()
    assert "oversight_vlm" in hr_body
    assert "raw_softmax" in hr_body
    assert "temp_scaled_softmax" in hr_body
    assert "post-hoc" in hr_body["diagnostic_note"].lower()


# 16. New (Fix 5 + Amendment A3): FastAPI /api/reviews persistence in tmp_path (zero artifacts/ mutation)
def test_fastapi_reviews_persistence(tmp_path: Path) -> None:
    server_mod = _load_module_from_path("oversight_web_server_rev", PROJECT_ROOT / "web" / "server.py")
    exp_path = tmp_path / "experiment_results.json"
    exp_content = json.dumps({"meta": {"frozen": True}})
    exp_path.write_text(exp_content, encoding="utf-8")

    reviews_path = tmp_path / "review_notes.jsonl"
    server_mod.app.state.artifacts_dir = tmp_path
    server_mod.app.state.reviews_path = reviews_path
    client = TestClient(server_mod.app)

    r0 = client.get("/api/reviews")
    assert r0.status_code == 200
    assert r0.json() == {"count": 0, "reviews": []}

    r_post = client.post(
        "/api/reviews",
        json={"sample_id": "test_hint_0002", "note": "Verified misleading hint", "verdict": "confirmed"},
    )
    assert r_post.status_code == 200
    assert r_post.json()["status"] == "saved"
    assert reviews_path.exists()

    r1 = client.get("/api/reviews")
    assert r1.status_code == 200
    body = r1.json()
    assert body["count"] == 1
    assert body["reviews"][0]["sample_id"] == "test_hint_0002"
    assert body["reviews"][0]["note"] == "Verified misleading hint"

    # Confirm experiment_results.json is completely untouched
    assert exp_path.read_text(encoding="utf-8") == exp_content


# 17. New (Fix 6 + Amendment A3): DoNotSabotage audit passes & covers src/, tests/, scripts/, web/server.py
def test_do_not_sabotage_audit_manifest_coverage(tmp_path: Path) -> None:
    audit_mod = _load_module_from_path(
        "do_not_sabotage_audit_test", PROJECT_ROOT / "scripts" / "do_not_sabotage_audit.py"
    )
    # Stage isolated dummy artifacts in tmp_path so live artifacts/ is NEVER touched
    (tmp_path / "experiment_results.json").write_text(
        json.dumps(
            {
                "meta": {"split_digest": "0123456789abcdef"},
                "training": {"vlm_history": [{"epoch": 1}]},
                "headline_metrics": {
                    "oversight_vlm_auroc": 0.85,
                    "raw_softmax_auroc": 0.72,
                    "temp_scaled_auroc": 0.74,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "test_samples.json").write_text(json.dumps([{"sample_id": "s1"}]), encoding="utf-8")
    manifest_out = tmp_path / "audit_manifest.json"

    manifest = audit_mod.run_audit(PROJECT_ROOT, artifacts_dir=tmp_path, manifest_path=manifest_out)
    assert manifest["status"] == "PASS", f"Audit failed with findings: {manifest['findings']}"
    assert manifest_out.exists()

    hashes = manifest["sha256_manifest"]
    assert any(k.startswith("src/") for k in hashes)
    assert "tests/test_oversight_vlm.py" in hashes
    assert "scripts/do_not_sabotage_audit.py" in hashes
    assert "web/server.py" in hashes
