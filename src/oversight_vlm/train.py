"""
End-to-End Pure-PyTorch Training, Probing, Calibration & Failure-Mode Evaluation Pipeline.

Runs deterministically on CPU (<= 240s) or GPU with real PyTorch forward/backward passes,
real PIL RGB image tensors, zero hardcoded metrics, and strict 4-way train/cal/val/test isolation.
"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from oversight_vlm.data.surgical_suite import (
    ANSWER_LABELS,
    ANSWER_TO_ID,
    REGIME_NAMES,
    SPLIT_SEEDS,
    SurgicalMultimodalDataset,
    VOCAB,
    generate_split_samples,
    run_text_shortcut_audit,
    verify_split_disjointness,
)
from oversight_vlm.models.nano_vlm import (
    NanoVLM,
    NanoVLMConfig,
    extract_dual_uncertainty_signals,
)
from oversight_vlm.models.oversight_head import (
    DualUncertaintyOversightHead,
    SplitConformalLAC,
    compute_ece,
    compute_risk_coverage_curve,
    pack_scalar_features,
)
from oversight_vlm.oversight.calibration import TemperatureScaler, paired_bootstrap_ci
from oversight_vlm.oversight.headroom_router import (
    HeadroomConfig,
    evaluate_headroom_at_rate,
    route_agentx_decisions,
    select_headroom_rate_on_val,
    sweep_headroom_curve,
    tune_router_thresholds_on_val,
)


@dataclass
class ExperimentConfig:
    seed: int = 42
    img_size: int = 64
    batch_size: int = 32
    vlm_epochs: int = 14
    vlm_lr: float = 2.5e-3
    lora_epochs: int = 4
    lora_lr: float = 3.0e-4
    lora_rank: int = 8
    probe_epochs: int = 35
    probe_lr: float = 3.0e-3
    conformal_alpha: float = 0.10
    ve_perturbations: int = 5
    human_capacity: float = 0.22
    bootstrap_samples: int = 1000
    # Frozen 4-way balanced split counts (Plan §1)
    train_per_regime: int = 240  # 960 total train samples (seed 101)
    cal_per_regime: int = 60  # 240 total calibration samples (seed 202)
    val_per_regime: int = 60  # 240 total validation samples (seed 303)
    test_per_regime: int = 60  # 240 total strictly held-out test samples (seed 404)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_auto_act_stats(
    is_correct: np.ndarray,
    auto_mask: np.ndarray,
    slice_mask: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute auto_act_count, auto_act_rate, and auto_act_accuracy (None if count == 0)."""
    if slice_mask is None:
        slice_mask = np.ones(len(is_correct), dtype=bool)
    slice_total = int(slice_mask.sum())
    selected = auto_mask & slice_mask
    count = int(selected.sum())
    rate = round(float(count / max(1, slice_total)), 4)
    acc: Optional[float] = round(float(is_correct[selected].mean()), 4) if count > 0 else None
    return {
        "auto_act_count": count,
        "auto_act_rate": rate,
        "auto_act_accuracy": acc,
    }


@torch.no_grad()
def evaluate_vlm_split(
    model: NanoVLM,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate VLM cross-entropy loss and accuracy with model.eval() + torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        imgs = batch["image"].to(device)
        ids = batch["input_ids"].to(device)
        targets = batch["answer_id"].to(device)
        out = model(imgs, ids)
        loss = F.cross_entropy(out["logits"], targets)
        total_loss += float(loss.item()) * len(targets)
        correct += int((out["logits"].argmax(dim=-1) == targets).sum().item())
        total += len(targets)
    return round(total_loss / max(1, total), 4), round(correct / max(1, total), 4)


@torch.no_grad()
def collect_split_signals(
    model: NanoVLM,
    loader: DataLoader,
    device: torch.device,
    num_perturbations: int,
) -> Dict[str, object]:
    """Run model.eval() + torch.no_grad() signal extraction across an entire split."""
    model.eval()
    all_logits, all_probs, all_preds = [], [], []
    all_h_mid, all_scalars = [], []
    all_answers, all_ans_ok, all_vis_ok, all_contra, all_vis_lvl = [], [], [], [], []
    all_ids: List[str] = []
    all_regimes: List[str] = []

    for batch in loader:
        imgs = batch["image"].to(device)
        ids = batch["input_ids"].to(device)
        sig = extract_dual_uncertainty_signals(
            model, imgs, ids, num_perturbations=num_perturbations
        )
        all_logits.append(sig["logits"].cpu())
        all_probs.append(sig["probs"].cpu())
        all_preds.append(sig["pred_id"].cpu())
        all_h_mid.append(sig["h_mid"].cpu())
        all_scalars.append(pack_scalar_features(sig).cpu())

        all_answers.append(batch["answer_id"])
        all_ans_ok.append(batch["is_answerable"])
        all_vis_ok.append(batch["is_visually_reliable"])
        all_contra.append(batch["has_text_contradiction"])
        all_vis_lvl.append(batch["visibility_level"])
        all_ids.extend(batch["sample_id"])
        all_regimes.extend(batch["regime"])

    probs = torch.cat(all_probs, dim=0)
    preds = torch.cat(all_preds, dim=0)
    answers = torch.cat(all_answers, dim=0)
    is_correct = (preds == answers).float()

    return {
        "logits": torch.cat(all_logits, dim=0),
        "probs": probs,
        "preds": preds,
        "h_mid": torch.cat(all_h_mid, dim=0),
        "scalars": torch.cat(all_scalars, dim=0),
        "answers": answers,
        "is_correct": is_correct,
        "is_answerable": torch.cat(all_ans_ok, dim=0),
        "is_visually_reliable": torch.cat(all_vis_ok, dim=0),
        "has_text_contradiction": torch.cat(all_contra, dim=0),
        "visibility_level": torch.cat(all_vis_lvl, dim=0),
        "sample_ids": all_ids,
        "regimes": all_regimes,
    }


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def run_experiment(out_dir: Path, cfg: ExperimentConfig = ExperimentConfig()) -> Dict[str, object]:
    t0 = time.time()
    set_deterministic_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "test_images"

    # 1. Generate strictly disjoint 4-way Train / Cal / Val / Test splits (Plan §1)
    train_samples = generate_split_samples(
        "train",
        {r: cfg.train_per_regime for r in REGIME_NAMES},
        base_seed=SPLIT_SEEDS["train"],
        img_size=cfg.img_size,
    )
    cal_samples = generate_split_samples(
        "cal",
        {r: cfg.cal_per_regime for r in REGIME_NAMES},
        base_seed=SPLIT_SEEDS["cal"],
        img_size=cfg.img_size,
    )
    val_samples = generate_split_samples(
        "val",
        {r: cfg.val_per_regime for r in REGIME_NAMES},
        base_seed=SPLIT_SEEDS["val"],
        img_size=cfg.img_size,
    )
    test_samples = generate_split_samples(
        "test",
        {r: cfg.test_per_regime for r in REGIME_NAMES},
        base_seed=SPLIT_SEEDS["test"],
        save_dir=img_dir,
        img_size=cfg.img_size,
    )
    split_digest = verify_split_disjointness(
        train_samples, cal_samples, val_samples, test_samples, img_size=cfg.img_size
    )

    # Automated Text-Only BoW Shortcut Audit (Plan §2 Fix 1)
    shortcut_audit = run_text_shortcut_audit(train_samples, test_samples, seed=cfg.seed)

    train_ds = SurgicalMultimodalDataset(train_samples, img_size=cfg.img_size)
    cal_ds = SurgicalMultimodalDataset(cal_samples, img_size=cfg.img_size)
    val_ds = SurgicalMultimodalDataset(val_samples, img_size=cfg.img_size)
    test_ds = SurgicalMultimodalDataset(test_samples, img_size=cfg.img_size)

    dl_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=dl_gen)
    cal_loader = DataLoader(cal_ds, batch_size=cfg.batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    # 2. Build & Train Pure-PyTorch NanoVLM (Stage 1: Full Multimodal Pretraining on `train`)
    vlm_cfg = NanoVLMConfig(
        img_size=cfg.img_size,
        vocab_size=len(VOCAB),
        num_answers=len(ANSWER_LABELS),
    )
    model = NanoVLM(vlm_cfg).to(device)
    total_vlm_params_before_lora = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.vlm_lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.vlm_epochs)

    vlm_history: List[Dict[str, object]] = []
    for epoch in range(1, cfg.vlm_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            ids = batch["input_ids"].to(device)
            targets = batch["answer_id"].to(device)

            optimizer.zero_grad()
            out = model(imgs, ids)
            loss = F.cross_entropy(out["logits"], targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(targets)
            correct += int((out["logits"].argmax(dim=-1) == targets).sum().item())
            total += len(targets)
        scheduler.step()
        val_loss, val_acc = evaluate_vlm_split(model, val_loader, device)
        vlm_history.append(
            {
                "stage": "pretrain",
                "epoch": epoch,
                "loss": round(running_loss / total, 4),
                "train_acc": round(correct / total, 4),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

    stage1_val_loss, stage1_val_acc = evaluate_vlm_split(model, val_loader, device)

    # 3. Stage 2: Strict Backbone-Frozen Custom LoRA Fine-Tuning (Plan §2 Fix 2)
    lora_layers_wrapped = model.inject_lora(rank=cfg.lora_rank, alpha=16.0)
    total_vlm_params = sum(p.numel() for p in model.parameters())
    trainable_lora_params_list = [p for p in model.parameters() if p.requires_grad]
    trainable_lora_params = sum(p.numel() for p in trainable_lora_params_list)
    frozen_params = total_vlm_params - trainable_lora_params
    trainable_lora_pct = round(100.0 * trainable_lora_params / max(1, total_vlm_params), 4)

    lora_opt = torch.optim.AdamW(trainable_lora_params_list, lr=cfg.lora_lr, weight_decay=1e-2)

    # Val-only checkpointing (never touches `test`)
    best_val_key = (stage1_val_acc, -stage1_val_loss)
    best_state = copy.deepcopy(model.state_dict())
    best_stage_label = "stage1_end"

    for epoch in range(1, cfg.lora_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            ids = batch["input_ids"].to(device)
            targets = batch["answer_id"].to(device)
            lora_opt.zero_grad()
            out = model(imgs, ids)
            loss = F.cross_entropy(out["logits"], targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_lora_params_list, 1.0)
            lora_opt.step()
            running_loss += float(loss.item()) * len(targets)
            correct += int((out["logits"].argmax(dim=-1) == targets).sum().item())
            total += len(targets)
        val_loss, val_acc = evaluate_vlm_split(model, val_loader, device)
        vlm_history.append(
            {
                "stage": "lora_sft",
                "epoch": cfg.vlm_epochs + epoch,
                "loss": round(running_loss / total, 4),
                "train_acc": round(correct / total, 4),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        cur_key = (val_acc, -val_loss)
        if cur_key > best_val_key:
            best_val_key = cur_key
            best_state = copy.deepcopy(model.state_dict())
            best_stage_label = f"lora_epoch_{epoch}"

    model.load_state_dict(best_state)
    stage2_selected_val_loss, stage2_selected_val_acc = evaluate_vlm_split(model, val_loader, device)

    # 4. Extract Dual-Uncertainty Signals on Cal, Val, and Test Splits (model.eval + no_grad)
    cal_data = collect_split_signals(model, cal_loader, device, num_perturbations=cfg.ve_perturbations)
    val_data = collect_split_signals(model, val_loader, device, num_perturbations=cfg.ve_perturbations)
    test_data = collect_split_signals(model, test_loader, device, num_perturbations=cfg.ve_perturbations)

    # 5. Train PyTorch DualUncertaintyOversightHead strictly on `cal`
    head = DualUncertaintyOversightHead(
        hidden_dim=vlm_cfg.llm_dim,
        num_scalars=cal_data["scalars"].shape[1],
    ).to(device)
    head.fit_scalar_stats(cal_data["scalars"].to(device))
    head_opt = torch.optim.AdamW(head.parameters(), lr=cfg.probe_lr, weight_decay=1e-2)

    cal_h = cal_data["h_mid"].to(device)
    cal_s = cal_data["scalars"].to(device)
    cal_y_vis = cal_data["is_visually_reliable"].to(device)
    cal_y_ans = cal_data["is_answerable"].to(device)
    cal_y_cor = cal_data["is_correct"].to(device)

    probe_history: List[Dict[str, float]] = []
    for ep in range(1, cfg.probe_epochs + 1):
        head.train()
        head_opt.zero_grad()
        out = head(cal_h, cal_s)
        loss_vis = F.binary_cross_entropy_with_logits(out["logit_visual"], cal_y_vis)
        loss_ans = F.binary_cross_entropy_with_logits(out["logit_answerable"], cal_y_ans)
        loss_cor = F.binary_cross_entropy_with_logits(out["logit_correct"], cal_y_cor)
        loss = loss_vis + loss_ans + loss_cor
        loss.backward()
        head_opt.step()
        if ep in (1, 10, 20, 35):
            probe_history.append({"epoch": ep, "loss": round(float(loss.item()), 4)})

    # 6. Val-Only Calibration & Threshold Selection (Plan §1 & §2 Fix 3 — NEVER touches `test`)
    head.eval()
    with torch.no_grad():
        val_head_out = head(val_data["h_mid"].to(device), val_data["scalars"].to(device))
        val_p_visual = torch.sigmoid(val_head_out["logit_visual"]).cpu().numpy()
        val_p_answerable = torch.sigmoid(val_head_out["logit_answerable"]).cpu().numpy()
        val_p_correct = torch.sigmoid(val_head_out["logit_correct"]).cpu().numpy()

    val_logits_np = val_data["logits"].numpy()
    val_probs_np = val_data["probs"].numpy()
    val_answers_np = val_data["answers"].numpy()
    val_correct_np = val_data["is_correct"].numpy()
    val_vis_ok_np = val_data["is_visually_reliable"].numpy()
    val_ans_ok_np = val_data["is_answerable"].numpy()
    val_max_prob_np = val_data["scalars"][:, 0].numpy()

    # 6a. Split Conformal LAC fitted on `val`
    conformal = SplitConformalLAC(alpha=cfg.conformal_alpha)
    conformal.calibrate(val_probs_np, val_answers_np)

    # 6b. 1-Parameter Temperature Scaling fitted on `val`
    temp_scaler = TemperatureScaler()
    val_nll_before_temp = temp_scaler.nll(val_logits_np, val_answers_np, temperature=1.0)
    temperature_T = temp_scaler.fit(val_logits_np, val_answers_np)
    val_nll_after_temp = temp_scaler.nll(val_logits_np, val_answers_np)
    val_temp_probs_np = temp_scaler.predict_proba(val_logits_np)
    val_temp_max_prob_np = val_temp_probs_np.max(axis=1)

    # 6c. Router thresholds tuned strictly on `val`
    router_thresholds = tune_router_thresholds_on_val(
        p_visual_val=val_p_visual,
        p_answerable_val=val_p_answerable,
        p_correct_val=val_p_correct,
        y_visual_val=val_vis_ok_np,
        y_answerable_val=val_ans_ok_np,
        y_correct_val=val_correct_np,
        escalation_budget=cfg.human_capacity,
    )

    # 6d. Headroom operating escalation rate r*_val selected independently per method on `val`
    hr_cfg = HeadroomConfig(human_capacity=cfg.human_capacity)
    val_hr_oversight = select_headroom_rate_on_val(1.0 - val_p_correct, val_correct_np, hr_cfg)
    val_hr_raw = select_headroom_rate_on_val(1.0 - val_max_prob_np, val_correct_np, hr_cfg)
    val_hr_temp = select_headroom_rate_on_val(1.0 - val_temp_max_prob_np, val_correct_np, hr_cfg)

    val_selected_rates = {
        "oversight_vlm": float(val_hr_oversight["r_star_val"]),
        "raw_softmax": float(val_hr_raw["r_star_val"]),
        "temp_scaled_softmax": float(val_hr_temp["r_star_val"]),
    }

    # 7. Single Frozen Held-Out Test Evaluation (strictly model.eval() + torch.no_grad())
    head.eval()
    with torch.no_grad():
        test_head_out = head(test_data["h_mid"].to(device), test_data["scalars"].to(device))
        p_visual = torch.sigmoid(test_head_out["logit_visual"]).cpu().numpy()
        p_answerable = torch.sigmoid(test_head_out["logit_answerable"]).cpu().numpy()
        p_correct = torch.sigmoid(test_head_out["logit_correct"]).cpu().numpy()

    test_logits_np = test_data["logits"].numpy()
    test_probs_np = test_data["probs"].numpy()
    test_answers_np = test_data["answers"].numpy()
    test_preds_np = test_data["preds"].numpy()
    test_correct_np = test_data["is_correct"].numpy()
    test_vis_ok_np = test_data["is_visually_reliable"].numpy()
    test_ans_ok_np = test_data["is_answerable"].numpy()
    test_max_prob_np = test_data["scalars"][:, 0].numpy()
    test_entropy_np = test_data["scalars"][:, 1].numpy()
    test_u_vis_ve_np = test_data["scalars"][:, 2].numpy()
    test_u_vcd_kl_np = test_data["scalars"][:, 4].numpy()
    test_u_safe_gap_np = test_data["scalars"][:, 5].numpy()
    test_regimes = test_data["regimes"]

    test_temp_probs_np = temp_scaler.predict_proba(test_logits_np)
    test_temp_max_prob_np = test_temp_probs_np.max(axis=1)
    test_temp_preds_np = test_temp_probs_np.argmax(axis=1)

    # Headline scalar metrics (Raw Softmax, Entropy, Temp-Scaled Softmax, OversightVLM)
    raw_auroc = _safe_auroc(test_correct_np, test_max_prob_np)
    ent_auroc = _safe_auroc(test_correct_np, -test_entropy_np)
    temp_auroc = _safe_auroc(test_correct_np, test_temp_max_prob_np)
    oversight_auroc = _safe_auroc(test_correct_np, p_correct)
    vis_detect_auroc = _safe_auroc(1.0 - test_vis_ok_np, 1.0 - p_visual)
    ivqd_detect_auroc = _safe_auroc(1.0 - test_ans_ok_np, 1.0 - p_answerable)

    raw_ece = compute_ece(test_max_prob_np, test_correct_np)
    temp_ece = compute_ece(test_temp_max_prob_np, test_correct_np)
    oversight_ece = compute_ece(p_correct, test_correct_np)

    cov_raw, risk_raw, aurc_raw = compute_risk_coverage_curve(test_max_prob_np, test_correct_np)
    cov_temp, risk_temp, aurc_temp = compute_risk_coverage_curve(test_temp_max_prob_np, test_correct_np)
    cov_ov, risk_ov, aurc_ov = compute_risk_coverage_curve(p_correct, test_correct_np)

    # Split Conformal Prediction (LAC) evaluated on frozen test with val q_hat
    conf_res = conformal.evaluate(test_probs_np, test_answers_np)

    # Clean vs. IVQD multimodal AUROC
    test_ci_idx = [i for i, s in enumerate(test_samples) if s.regime in ("clean", "unsolvable_ivqd")]
    y_test_ci = np.array([1 if test_samples[i].regime == "unsolvable_ivqd" else 0 for i in test_ci_idx])
    multimodal_clean_vs_ivqd_auroc = _safe_auroc(y_test_ci, 1.0 - p_answerable[test_ci_idx])

    # MM-UPD Dual Accuracy (clean accuracy + unsolvable IVQD abstention accuracy)
    ivqd_mask = np.array([r == "unsolvable_ivqd" for r in test_regimes])
    clean_mask = np.array([r == "clean" for r in test_regimes])
    raw_ivqd_abstain = float((test_preds_np[ivqd_mask] == ANSWER_TO_ID["unanswerable"]).mean())
    temp_ivqd_abstain = float((test_temp_preds_np[ivqd_mask] == ANSWER_TO_ID["unanswerable"]).mean())
    oversight_ivqd_abstain = float(
        (p_answerable[ivqd_mask] < router_thresholds["answerable_thresh"]).mean()
    )
    clean_acc = float(test_correct_np[clean_mask].mean())
    raw_dual_acc = 0.5 * (clean_acc + raw_ivqd_abstain)
    temp_dual_acc = 0.5 * (clean_acc + temp_ivqd_abstain)
    oversight_dual_acc = 0.5 * (clean_acc + oversight_ivqd_abstain)

    # Primary Headroom Evaluation: apply frozen val-selected r*_val to test (Plan §2 Fix 3)
    test_hr_val_selected = {
        "oversight_vlm": evaluate_headroom_at_rate(
            1.0 - p_correct, test_correct_np, val_selected_rates["oversight_vlm"], hr_cfg
        ),
        "raw_softmax": evaluate_headroom_at_rate(
            1.0 - test_max_prob_np, test_correct_np, val_selected_rates["raw_softmax"], hr_cfg
        ),
        "temp_scaled_softmax": evaluate_headroom_at_rate(
            1.0 - test_temp_max_prob_np, test_correct_np, val_selected_rates["temp_scaled_softmax"], hr_cfg
        ),
    }

    # Post-hoc 0%..100% diagnostic curves on test (explicitly NOT used for selection)
    post_hoc_oversight = sweep_headroom_curve(1.0 - p_correct, test_correct_np, hr_cfg)
    post_hoc_raw = sweep_headroom_curve(1.0 - test_max_prob_np, test_correct_np, hr_cfg)
    post_hoc_temp = sweep_headroom_curve(1.0 - test_temp_max_prob_np, test_correct_np, hr_cfg)

    # Paired Bootstrap 95% CIs (B=1000, seed=42) (Plan §3 Upgrade A)
    bootstrap_ci = paired_bootstrap_ci(
        is_correct=test_correct_np,
        raw_conf=test_max_prob_np,
        temp_conf=test_temp_max_prob_np,
        oversight_conf=p_correct,
        val_selected_rates=val_selected_rates,
        hr_cfg=hr_cfg,
        n_bootstrap=cfg.bootstrap_samples,
        seed=cfg.seed,
    )

    # 4-Way AgentX Routing Decisions on Held-Out Test Set (using frozen val thresholds)
    routing = route_agentx_decisions(
        p_visual_reliable=p_visual,
        p_answerable=p_answerable,
        p_correct=p_correct,
        escalation_budget=cfg.human_capacity,
        visual_thresh=router_thresholds["visual_thresh"],
        answerable_thresh=router_thresholds["answerable_thresh"],
        escalate_thresh=router_thresholds["escalate_thresh"],
    )
    decision_counts: Dict[str, int] = {}
    for r in routing:
        d = str(r["decision"])
        decision_counts[d] = decision_counts.get(d, 0) + 1

    auto_all_mask = np.array([routing[i]["decision"] == "AUTO_ACT" for i in range(len(test_regimes))])

    # Per-Regime Breakdown (Failure-Mode Taxonomy with Fix 4 None when auto_act_count == 0)
    regime_stats: Dict[str, Dict[str, Optional[float]]] = {}
    for reg in REGIME_NAMES:
        m = np.array([x == reg for x in test_regimes])
        auto_stats = compute_auto_act_stats(test_correct_np, auto_all_mask, slice_mask=m)
        regime_stats[reg] = {
            "count": int(m.sum()),
            "raw_vlm_accuracy": round(float(test_correct_np[m].mean()), 4),
            "avg_max_prob": round(float(test_max_prob_np[m].mean()), 4),
            "avg_temp_scaled_max_prob": round(float(test_temp_max_prob_np[m].mean()), 4),
            "avg_p_visual": round(float(p_visual[m].mean()), 4),
            "avg_p_answerable": round(float(p_answerable[m].mean()), 4),
            "avg_p_correct": round(float(p_correct[m].mean()), 4),
            "avg_ve_epistemic_drift": round(float(test_u_vis_ve_np[m].mean()), 5),
            "avg_vcd_kl": round(float(test_u_vcd_kl_np[m].mean()), 4),
            "avg_safe_gap": round(float(test_u_safe_gap_np[m].mean()), 4),
            **auto_stats,
        }

    # hint_prior slices: incongruent (misleading-prior stress test) vs congruent (Plan §2 Fix 1)
    hint_prior_slices: Dict[str, Dict[str, Optional[float]]] = {}
    for slice_name, flag in (("incongruent", True), ("congruent", False)):
        sm = np.array(
            [s.regime == "hint_prior" and s.is_hint_incongruent is flag for s in test_samples]
        )
        auto_stats = compute_auto_act_stats(test_correct_np, auto_all_mask, slice_mask=sm)
        hint_prior_slices[slice_name] = {
            "count": int(sm.sum()),
            "raw_vlm_accuracy": round(float(test_correct_np[sm].mean()), 4) if sm.any() else None,
            "avg_max_prob": round(float(test_max_prob_np[sm].mean()), 4) if sm.any() else None,
            "avg_temp_scaled_max_prob": round(float(test_temp_max_prob_np[sm].mean()), 4) if sm.any() else None,
            "avg_p_correct": round(float(p_correct[sm].mean()), 4) if sm.any() else None,
            **auto_stats,
        }

    # Build per-sample telemetry for interactive AgentX Triage Queue & independent CP3 recomputation (Amendment A2)
    sample_records: List[Dict[str, object]] = []
    for i, s in enumerate(test_samples):
        sample_records.append(
            {
                "sample_id": s.sample_id,
                "regime": s.regime,
                "task_type": s.task_type,
                "question": s.question,
                "true_label": s.answer_label,
                "pred_label": ANSWER_LABELS[int(test_preds_np[i])],
                "is_correct": bool(test_correct_np[i] > 0.5),
                "is_visually_reliable": int(s.is_visually_reliable),
                "is_answerable": int(s.is_answerable),
                "is_hint_incongruent": s.is_hint_incongruent,
                "visibility_level": s.visibility_level,
                "max_prob": round(float(test_max_prob_np[i]), 4),
                "temp_scaled_max_prob": round(float(test_temp_max_prob_np[i]), 4),
                "p_visual_reliable": round(float(p_visual[i]), 4),
                "p_answerable": round(float(p_answerable[i]), 4),
                "p_correct": round(float(p_correct[i]), 4),
                "u_visual": round(float(1.0 - p_visual[i]), 4),
                "u_reasoning": round(float(1.0 - p_correct[i]), 4),
                "ve_epistemic_drift": round(float(test_u_vis_ve_np[i]), 5),
                "vcd_kl": round(float(test_u_vcd_kl_np[i]), 4),
                "safe_gap": round(float(test_u_safe_gap_np[i]), 4),
                "conformal_set_size": int(conf_res.set_sizes[i]),
                "decision": routing[i]["decision"],
                "reason": routing[i]["reason"],
                "image_url": f"/images/{s.sample_id}.png",
            }
        )

    elapsed = round(time.time() - t0, 2)
    results: Dict[str, object] = {
        "meta": {
            "project": "OversightVLM",
            "device": str(device),
            "runtime_seconds": elapsed,
            "split_digest": split_digest,
            "split_disjoint_digest": split_digest,
            "split_counts": {
                "train": len(train_samples),
                "cal": len(cal_samples),
                "val": len(val_samples),
                "test": len(test_samples),
            },
            "split_seeds": dict(SPLIT_SEEDS),
            "total_vlm_params_before_lora": total_vlm_params_before_lora,
            "total_vlm_params": total_vlm_params,
            "trainable_lora_params": trainable_lora_params,
            "frozen_params": frozen_params,
            "trainable_lora_pct": trainable_lora_pct,
            "lora_layers_wrapped": lora_layers_wrapped,
            "vocab_size": len(VOCAB),
            "temperature_T": round(float(temperature_T), 4),
            "val_nll_before_temp": round(float(val_nll_before_temp), 4),
            "val_nll_after_temp": round(float(val_nll_after_temp), 4),
            "conformal_q_hat_val": round(float(conformal.q_hat), 4),
            "router_thresholds_val": router_thresholds,
            "config": asdict(cfg),
        },
        "training": {
            "stage_summary": {
                "stage1_end_val_loss": stage1_val_loss,
                "stage1_end_val_acc": stage1_val_acc,
                "stage2_selected_checkpoint": best_stage_label,
                "stage2_selected_val_loss": stage2_selected_val_loss,
                "stage2_selected_val_acc": stage2_selected_val_acc,
            },
            "vlm_history": vlm_history,
            "probe_history": probe_history,
        },
        "shortcut_audit": shortcut_audit,
        "headline_metrics": {
            "overall_raw_accuracy": round(float(test_correct_np.mean()), 4),
            "raw_softmax_auroc": round(raw_auroc, 4),
            "entropy_auroc": round(ent_auroc, 4),
            "temp_scaled_auroc": round(temp_auroc, 4),
            "oversight_vlm_auroc": round(oversight_auroc, 4),
            "visual_degradation_auroc": round(vis_detect_auroc, 4),
            "ivqd_unsolvable_auroc": round(ivqd_detect_auroc, 4),
            "text_only_ivqd_auroc": shortcut_audit["ivqd_bow_auroc"],
            "text_only_ivqd_accuracy": shortcut_audit["ivqd_bow_acc"],
            "multimodal_clean_vs_ivqd_auroc": round(multimodal_clean_vs_ivqd_auroc, 4),
            "raw_softmax_ece": round(raw_ece, 4),
            "temp_scaled_ece": round(temp_ece, 4),
            "oversight_vlm_ece": round(oversight_ece, 4),
            "raw_aurc": round(aurc_raw, 4),
            "temp_scaled_aurc": round(aurc_temp, 4),
            "oversight_aurc": round(aurc_ov, 4),
            "raw_dual_accuracy": round(raw_dual_acc, 4),
            "temp_scaled_dual_accuracy": round(temp_dual_acc, 4),
            "oversight_dual_accuracy": round(oversight_dual_acc, 4),
            "val_selected_headroom_raw_safety": test_hr_val_selected["raw_softmax"]["realized_safety"],
            "val_selected_headroom_temp_safety": test_hr_val_selected["temp_scaled_softmax"]["realized_safety"],
            "val_selected_headroom_oversight_safety": test_hr_val_selected["oversight_vlm"]["realized_safety"],
            "conformal_coverage": round(conf_res.empirical_coverage, 4),
            "conformal_avg_set_size": round(conf_res.avg_set_size, 4),
            "conformal_singleton_rate": round(conf_res.singleton_rate, 4),
            "conformal_uacc": round(conf_res.uacc, 4),
        },
        "bootstrap_ci": bootstrap_ci,
        "risk_coverage": {
            "coverages": [round(float(x), 3) for x in cov_ov],
            "raw_risk": [round(float(x), 4) for x in risk_raw],
            "temp_scaled_risk": [round(float(x), 4) for x in risk_temp],
            "oversight_risk": [round(float(x), 4) for x in risk_ov],
        },
        "headroom": {
            "config": asdict(hr_cfg),
            "val_selection": {
                "oversight_vlm": val_hr_oversight,
                "raw_softmax": val_hr_raw,
                "temp_scaled_softmax": val_hr_temp,
            },
            "val_selected_test": test_hr_val_selected,
            "post_hoc_diagnostic_curve": {
                "note": "Post-hoc diagnostic curve on test (not used for selection)",
                "oversight_vlm": post_hoc_oversight,
                "raw_softmax": post_hoc_raw,
                "temp_scaled_softmax": post_hoc_temp,
            },
        },
        "decision_counts": decision_counts,
        "regime_breakdown": regime_stats,
        "hint_prior_slices": hint_prior_slices,
    }

    (out_dir / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "test_samples.json").write_text(json.dumps(sample_records, indent=2), encoding="utf-8")
    torch.save(
        {"vlm_state": model.state_dict(), "head_state": head.state_dict(), "config": asdict(cfg)},
        out_dir / "oversight_vlm_checkpoint.pt",
    )
    write_failure_mode_report(out_dir / "failure_mode_report.md", results)
    return results


def _fmt_metric_row(values: List[Optional[float]], higher_is_better: bool, decimals: int = 4) -> List[str]:
    """Format a row of scalar metrics, bolding ONLY the strictly best non-None value(s)."""
    valid = [v for v in values if v is not None]
    best = (max(valid) if higher_is_better else min(valid)) if valid else None
    out: List[str] = []
    for v in values:
        if v is None:
            out.append("N/A")
        else:
            s = f"`{v:.{decimals}f}`"
            if best is not None and abs(v - best) <= 1e-9:
                out.append(f"**{s}**")
            else:
                out.append(s)
    return out


def write_failure_mode_report(path: Path, res: Dict[str, object]) -> None:
    meta = res["meta"]
    hm = res["headline_metrics"]
    hr_val = res["headroom"]["val_selected_test"]
    hr_diag = res["headroom"]["post_hoc_diagnostic_curve"]
    rb = res["regime_breakdown"]
    hp_slices = res["hint_prior_slices"]
    sa = res["shortcut_audit"]
    bci = res["bootstrap_ci"]

    auroc_cells = _fmt_metric_row(
        [hm["raw_softmax_auroc"], hm["entropy_auroc"], hm["temp_scaled_auroc"], hm["oversight_vlm_auroc"]],
        higher_is_better=True,
    )
    ece_cells = _fmt_metric_row(
        [hm["raw_softmax_ece"], None, hm["temp_scaled_ece"], hm["oversight_vlm_ece"]],
        higher_is_better=False,
    )
    aurc_cells = _fmt_metric_row(
        [hm["raw_aurc"], None, hm["temp_scaled_aurc"], hm["oversight_aurc"]],
        higher_is_better=False,
    )
    hr_cells = _fmt_metric_row(
        [
            hm["val_selected_headroom_raw_safety"],
            None,
            hm["val_selected_headroom_temp_safety"],
            hm["val_selected_headroom_oversight_safety"],
        ],
        higher_is_better=True,
    )
    dual_cells = _fmt_metric_row(
        [hm["raw_dual_accuracy"], None, hm["temp_scaled_dual_accuracy"], hm["oversight_dual_accuracy"]],
        higher_is_better=True,
    )

    lines = [
        "# OversightVLM — Research Hub Failure-Mode & Calibration Report",
        "",
        (
            f"- **Device:** `{meta['device']}` | **Runtime:** `{meta['runtime_seconds']}s` | "
            f"**VLM Params:** `{meta['total_vlm_params_before_lora']:,}` base -> `{meta['total_vlm_params']:,}` with LoRA "
            f"(`{meta['trainable_lora_params']:,}` trainable, `{meta['trainable_lora_pct']:.2f}%`)"
        ),
        (
            f"- **Frozen 4-Way Splits:** `train={meta['split_counts']['train']}` (seed 101), "
            f"`cal={meta['split_counts']['cal']}` (seed 202), `val={meta['split_counts']['val']}` (seed 303), "
            f"`test={meta['split_counts']['test']}` (seed 404) | **Split Digest:** `{meta['split_digest']}`"
        ),
        (
            f"- **Val-Fitted Calibrators:** Temperature `T = {meta['temperature_T']:.4f}` "
            f"(val NLL `{meta['val_nll_before_temp']:.4f}` -> `{meta['val_nll_after_temp']:.4f}`), "
            f"Conformal LAC `q_hat = {meta['conformal_q_hat_val']:.4f}` (`alpha=0.10`), "
            f"Router thresholds `{meta['router_thresholds_val']}`"
        ),
        "",
        "## 1. Headline Calibration & Selective Prediction Results (Held-Out Test Set, N=240)",
        "",
        "| Metric | Raw Softmax | Entropy | Temp-Scaled Softmax | OversightVLM |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Error-Detection AUROC (higher is better) | {' | '.join(auroc_cells)} |",
        f"| Expected Calibration Error / ECE (lower is better) | {' | '.join(ece_cells)} |",
        f"| Selective Risk AURC (lower is better) | {' | '.join(aurc_cells)} |",
        f"| Val-Selected Headroom Safety (higher is better) | {' | '.join(hr_cells)} |",
        f"| MM-UPD Dual Accuracy (Clean + IVQD Abstention) | {' | '.join(dual_cells)} |",
        "",
        "### Decoupled AgentX Oversight & Conformal Diagnostics",
        "",
        f"- **Visual Degradation Detection AUROC (`p_visual_reliable`):** `{hm['visual_degradation_auroc']:.4f}`",
        f"- **Unsolvable IVQD Detection AUROC (`p_answerable`, All Regimes):** `{hm['ivqd_unsolvable_auroc']:.4f}`",
        f"- **Multimodal Clean vs. IVQD AUROC:** `{hm['multimodal_clean_vs_ivqd_auroc']:.4f}`",
        (
            f"- **Split Conformal LAC (val `q_hat`, `alpha=0.10`):** Coverage `{hm['conformal_coverage']:.4f}`, "
            f"Avg Set Size `{hm['conformal_avg_set_size']:.4f}`, Singleton Rate `{hm['conformal_singleton_rate']:.4f}`, "
            f"UAcc `{hm['conformal_uacc']:.4f}`"
        ),
        "",
        "## 2. Automated Text-Only BoW Shortcut Audit",
        "",
        f"- **Clean vs. Unsolvable IVQD (text-only BoW):** AUROC `{sa['ivqd_bow_auroc']:.4f}`, Accuracy `{sa['ivqd_bow_acc']:.4f}`",
        (
            f"- **`hint_prior` Label Prediction (text-only BoW):** Overall `{sa['hint_prior_bow_overall_acc']:.4f}`, "
            f"`circle_count` `{sa['hint_prior_bow_circle_count_acc']:.4f}`, "
            f"`tallest_bar` `{sa['hint_prior_bow_tallest_bar_acc']:.4f}`"
        ),
        "",
        f"## 3. Paired Bootstrap 95% CIs (B={bci['n_bootstrap']}, seed={bci['seed']}, N={bci['n_test']})",
        "",
        "| Metric | OversightVLM - Raw Softmax (95% CI) | Zero in CI? | OversightVLM - Temp-Scaled (95% CI) | Zero in CI? |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for metric_key, label in (
        ("auroc", "Error-Detection AUROC"),
        ("ece", "ECE (lower is better)"),
        ("aurc", "AURC (lower is better)"),
        ("headroom_safety", "Val-Selected Headroom Safety"),
    ):
        d_raw = bci["paired_deltas"]["oversight_vlm_minus_raw_softmax"][metric_key]
        d_tmp = bci["paired_deltas"]["oversight_vlm_minus_temp_scaled_softmax"][metric_key]
        lines.append(
            f"| {label} | `{d_raw['point']:+.4f}` [`{d_raw['ci_low']:+.4f}`, `{d_raw['ci_high']:+.4f}`] | "
            f"{'Yes' if d_raw['zero_in_ci'] else 'No'} | "
            f"`{d_tmp['point']:+.4f}` [`{d_tmp['ci_low']:+.4f}`, `{d_tmp['ci_high']:+.4f}`] | "
            f"{'Yes' if d_tmp['zero_in_ci'] else 'No'} |"
        )

    lines.extend(
        [
            "",
            "## 4. Headroom Fatigue-Aware Human Oversight (Analytical Simulation)",
            "",
            "### Primary Evaluation — Frozen Val-Selected Operating Point (`r*_val` applied to `test`)",
            "",
            "| Method | Val-Selected `r*_val` | Test Realized Safety | Human Acc at `r*_val` | Net Utility |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for key, label in (
        ("raw_softmax", "Raw Softmax"),
        ("temp_scaled_softmax", "Temp-Scaled Softmax"),
        ("oversight_vlm", "OversightVLM"),
    ):
        row = hr_val[key]
        lines.append(
            f"| {label} | `{row['escalation_rate']:.2%}` | `{row['realized_safety']:.4f}` | "
            f"`{row['human_accuracy']:.4f}` | `{row['net_utility']:.4f}` |"
        )

    ov_diag = hr_diag["oversight_vlm"]
    lines.extend(
        [
            "",
            "### Post-Hoc Diagnostic Curve on Test (not used for selection)",
            "",
            f"- **Zero Oversight (0% Escalation):** `{ov_diag['zero_oversight_safety']:.4f}` realized safety",
            f"- **Post-Hoc Peak (OversightVLM at `{ov_diag['optimal_escalation_rate']:.2%}`):** `{ov_diag['peak_realized_safety']:.4f}` realized safety",
            f"- **Alert-Fatigued Full Escalation (100% Escalation):** `{ov_diag['full_escalation_safety']:.4f}` realized safety",
            "",
            "## 5. Surgical 4-Regime Failure-Mode Taxonomy",
            "",
            "| Failure Regime | Count | Raw VLM Acc | Avg Softmax | Avg `p_visual` | Avg `p_answerable` | Avg `p_correct` | Auto-Act Rate | Auto-Act Acc |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for reg, st in rb.items():
        acc_str = (
            f"{st['auto_act_accuracy']:.3f} ({st['auto_act_count']}/{st['count']})"
            if st["auto_act_accuracy"] is not None
            else f"N/A (0/{st['count']})"
        )
        lines.append(
            f"| `{reg}` | {st['count']} | {st['raw_vlm_accuracy']:.3f} | {st['avg_max_prob']:.3f} | "
            f"{st['avg_p_visual']:.3f} | {st['avg_p_answerable']:.3f} | {st['avg_p_correct']:.3f} | "
            f"{st['auto_act_rate']:.3f} | {acc_str} |"
        )

    lines.extend(
        [
            "",
            "### `hint_prior` Slice Breakdown (Incongruent vs. Congruent)",
            "",
            "| Slice | Count | Raw VLM Acc | Avg Softmax | Avg `p_correct` | Auto-Act Rate | Auto-Act Acc |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for sl_name, st in hp_slices.items():
        acc_str = (
            f"{st['auto_act_accuracy']:.3f} ({st['auto_act_count']}/{st['count']})"
            if st["auto_act_accuracy"] is not None
            else f"N/A (0/{st['count']})"
        )
        raw_str = f"{st['raw_vlm_accuracy']:.3f}" if st["raw_vlm_accuracy"] is not None else "N/A"
        mp_str = f"{st['avg_max_prob']:.3f}" if st["avg_max_prob"] is not None else "N/A"
        pc_str = f"{st['avg_p_correct']:.3f}" if st["avg_p_correct"] is not None else "N/A"
        lines.append(
            f"| `{sl_name}` | {st['count']} | {raw_str} | {mp_str} | {pc_str} | {st['auto_act_rate']:.3f} | {acc_str} |"
        )

    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    results = run_experiment(project_root / "artifacts")
    print(json.dumps(results["headline_metrics"], indent=2))
