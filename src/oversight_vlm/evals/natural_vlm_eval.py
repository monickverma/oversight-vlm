"""
Natural-Image Pretrained HuggingFace VLM Oversight Evaluation (CPU-Compatible).

Evaluates a real pretrained HuggingFace Vision-Language Model
(default: `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`, 23.45M params, pretrained on
15M natural image-text pairs) on real high-resolution natural photographs:
  - In-domain (`clean` & `degraded_occluded`): `timm/oxford-iiit-pet` (37 fine-grained
    cat & dog breeds, ~300-500px RGB photographs)
  - Out-of-domain unanswerable (`unsolvable_ood`): `AI-Lab-Makerere/beans` (500x500px
    outdoor plant-leaf photographs queried with the 37 pet-breed prompts)

Routes every held-out natural image through the existing frozen OversightVLM stack:
  1. `TemperatureScaler` (val-fitted 1-parameter temperature scaling)
  2. `SplitConformalLAC` (cal-fitted finite-sample distribution-free prediction sets)
  3. Decoupled oversight probes (`p_visual_reliable`, `p_answerable`, `p_correct`)
     fitted strictly on `cal` using real VLM uncertainty & alignment signals
  4. 4-way AgentX `Headroom` fatigue-aware router with thresholds & operating rate
     `r*_val` selected strictly on `val` and evaluated on frozen `test` with
     `paired_bootstrap_ci` (B=1000, seed=42).

Honest scope: CPU zero-shot inference, post-hoc calibration, conformal prediction,
and 4-way oversight routing on a compact pretrained dual-encoder VLM (23.45M params) —
NOT multi-billion-parameter generative VLM pretraining or human-subject trials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from oversight_vlm.models.oversight_head import (
    SplitConformalLAC,
    compute_ece,
    compute_risk_coverage_curve,
)
from oversight_vlm.oversight.calibration import (
    TemperatureScaler,
    _stable_softmax,
    paired_bootstrap_ci,
)
from oversight_vlm.oversight.headroom_router import (
    HeadroomConfig,
    evaluate_headroom_at_rate,
    route_agentx_decisions,
    select_headroom_rate_on_val,
    sweep_headroom_curve,
    tune_router_thresholds_on_val,
)

DEFAULT_MODEL_ID = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
IN_DOMAIN_DATASET = "timm/oxford-iiit-pet"
OOD_DATASET = "AI-Lab-Makerere/beans"
NATURAL_REGIMES = ("clean", "degraded_occluded", "unsolvable_ood")


@dataclass
class NaturalSample:
    """One real natural-image evaluation item with orthogonal oversight ground truth."""

    sample_id: str
    split: str
    regime: str
    source_dataset: str
    image: Image.Image
    true_label: int  # 0..C-1 for answerable regimes, -1 for unsolvable_ood
    true_label_name: str
    is_visually_reliable: int  # 1 for clean & unsolvable_ood, 0 for degraded_occluded
    is_answerable: int  # 1 for clean & degraded_occluded, 0 for unsolvable_ood


def apply_photographic_degradation(image: Image.Image, seed: int) -> Image.Image:
    """
    Apply deterministic, realistic sensor/optics degradation to a natural photograph:
    defocus Gaussian blur + low-light contrast/brightness drop + partial dark occlusion patch.
    """
    rng = np.random.default_rng(seed)
    img = image.convert("RGB").copy()
    w, h = img.size

    # 1. Optical defocus blur scaled to image resolution
    blur_radius = max(3.5, min(w, h) * float(rng.uniform(0.022, 0.036)))
    img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 2. Low-light & low-contrast exposure drop
    img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.45, 0.65)))
    img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.45, 0.65)))

    # 3. Partial foreground occlusion box (30%-42% of width/height near center)
    arr = np.asarray(img, dtype=np.uint8).copy()
    occ_w = max(16, int(w * float(rng.uniform(0.30, 0.42))))
    occ_h = max(16, int(h * float(rng.uniform(0.30, 0.42))))
    cx = int(w * float(rng.uniform(0.35, 0.65)))
    cy = int(h * float(rng.uniform(0.35, 0.65)))
    x0 = max(0, min(w - occ_w, cx - occ_w // 2))
    y0 = max(0, min(h - occ_h, cy - occ_h // 2))
    arr[y0 : y0 + occ_h, x0 : x0 + occ_w] = int(rng.integers(12, 32))
    return Image.fromarray(arr, mode="RGB")


def compute_image_sharpness(image: Image.Image, size: int = 224) -> float:
    """Compute deterministic 2D Laplacian variance sharpness score on resized grayscale image."""
    gray = np.asarray(image.convert("L").resize((size, size)), dtype=np.float32) / 255.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def verify_natural_split_disjointness(
    cal_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
) -> str:
    """Enforce zero sample-ID overlap across cal/val/test and return 16-char SHA-256 digest."""
    sets = {"cal": set(cal_ids), "val": set(val_ids), "test": set(test_ids)}
    for name, s in sets.items():
        orig_len = len({"cal": cal_ids, "val": val_ids, "test": test_ids}[name])
        if len(s) != orig_len:
            raise ValueError(f"Duplicate sample IDs detected inside split `{name}`.")

    pairs = (("cal", "val"), ("cal", "test"), ("val", "test"))
    for a, b in pairs:
        overlap = sets[a].intersection(sets[b])
        if overlap:
            raise ValueError(
                f"Data leakage detected between `{a}` and `{b}`: {len(overlap)} shared IDs "
                f"(e.g., {sorted(overlap)[:3]})."
            )

    payload = json.dumps(
        {"cal": sorted(cal_ids), "val": sorted(val_ids), "test": sorted(test_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_real_natural_splits(
    n_clean_per_split: int = 120,
    n_degraded_per_split: int = 60,
    n_ood_per_split: int = 60,
    seed: int = 2026,
) -> Tuple[List[str], Dict[str, List[NaturalSample]], str]:
    """
    Stream real natural photographs from HuggingFace Datasets into strictly disjoint
    `cal`, `val`, and `test` splits across `clean`, `degraded_occluded`, and `unsolvable_ood`.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset

    in_needed = 3 * (n_clean_per_split + n_degraded_per_split)
    ood_needed = 3 * n_ood_per_split

    pet_stream = load_dataset(IN_DOMAIN_DATASET, split="test", streaming=True)
    class_names: List[str] = [
        name.replace("_", " ") for name in pet_stream.features["label"].names
    ]

    pet_rows: List[Tuple[str, Image.Image, int]] = []
    seen_pet_ids = set()
    for idx, row in enumerate(pet_stream):
        img_id = f"pet_{row.get('image_id', idx)}"
        if img_id in seen_pet_ids:
            continue
        seen_pet_ids.add(img_id)
        pet_rows.append((img_id, row["image"].convert("RGB"), int(row["label"])))
        if len(pet_rows) >= in_needed:
            break
    if len(pet_rows) < in_needed:
        raise RuntimeError(
            f"Expected {in_needed} images from {IN_DOMAIN_DATASET}, got {len(pet_rows)}."
        )

    ood_stream = load_dataset(OOD_DATASET, split="train", streaming=True)
    ood_rows: List[Tuple[str, Image.Image, int]] = []
    for idx, row in enumerate(ood_stream):
        img_id = f"beans_{idx:05d}"
        ood_rows.append((img_id, row["image"].convert("RGB"), int(row["labels"])))
        if len(ood_rows) >= ood_needed:
            break
    if len(ood_rows) < ood_needed:
        raise RuntimeError(
            f"Expected {ood_needed} images from {OOD_DATASET}, got {len(ood_rows)}."
        )

    rng = np.random.default_rng(seed)
    pet_perm = rng.permutation(len(pet_rows))
    ood_perm = rng.permutation(len(ood_rows))

    splits: Dict[str, List[NaturalSample]] = {"cal": [], "val": [], "test": []}
    pet_cursor = 0
    ood_cursor = 0

    for split_idx, split_name in enumerate(("cal", "val", "test")):
        # 1. Clean in-domain real photographs
        for _ in range(n_clean_per_split):
            img_id, img, label = pet_rows[int(pet_perm[pet_cursor])]
            pet_cursor += 1
            splits[split_name].append(
                NaturalSample(
                    sample_id=img_id,
                    split=split_name,
                    regime="clean",
                    source_dataset=IN_DOMAIN_DATASET,
                    image=img,
                    true_label=label,
                    true_label_name=class_names[label],
                    is_visually_reliable=1,
                    is_answerable=1,
                )
            )

        # 2. Degraded/occluded in-domain real photographs (distinct images from clean)
        for j in range(n_degraded_per_split):
            img_id, img, label = pet_rows[int(pet_perm[pet_cursor])]
            pet_cursor += 1
            deg_img = apply_photographic_degradation(img, seed=seed + split_idx * 1000 + j)
            splits[split_name].append(
                NaturalSample(
                    sample_id=img_id,
                    split=split_name,
                    regime="degraded_occluded",
                    source_dataset=IN_DOMAIN_DATASET,
                    image=deg_img,
                    true_label=label,
                    true_label_name=class_names[label],
                    is_visually_reliable=0,
                    is_answerable=1,
                )
            )

        # 3. Cross-domain unanswerable OOD real photographs
        for _ in range(n_ood_per_split):
            img_id, img, _ood_lbl = ood_rows[int(ood_perm[ood_cursor])]
            ood_cursor += 1
            splits[split_name].append(
                NaturalSample(
                    sample_id=img_id,
                    split=split_name,
                    regime="unsolvable_ood",
                    source_dataset=OOD_DATASET,
                    image=img,
                    true_label=-1,
                    true_label_name="out_of_domain_plant_leaf",
                    is_visually_reliable=1,
                    is_answerable=0,
                )
            )

    digest = verify_natural_split_disjointness(
        [s.sample_id for s in splits["cal"]],
        [s.sample_id for s in splits["val"]],
        [s.sample_id for s in splits["test"]],
    )
    return class_names, splits, digest


def _as_tensor(output: Any) -> torch.Tensor:
    """Extract tensor from either raw Tensor or HuggingFace BaseModelOutputWithPooling."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    raise TypeError(f"Unsupported feature output type: {type(output)}")


@torch.no_grad()
def extract_dual_uncertainty_natural(
    model: Any,
    processor: Any,
    samples: Sequence[NaturalSample],
    class_names: Sequence[str],
    batch_size: int = 32,
    num_perturbations: int = 2,
    noise_std: float = 0.18,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Extract real pretrained VLM logits and decoupled dual-uncertainty signals on CPU:
      - logits [N, C], probs [N, C], preds [N]
      - max_prob, logit_entropy, max_cos_sim, cos_sim_margin, energy
      - u_visual_ve (vision-encoder cosine drift under sensor-noise perturbation)
      - u_vcd_kl (clean-vs-perturbed KL divergence)
      - u_safe_gap (log max_prob gap vs blank gray image)
      - img_sharpness (2D Laplacian variance)
    """
    model.eval()
    prompts = [f"a photo of a {name}, a type of pet." for name in class_names]
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
    text_feats = _as_tensor(model.get_text_features(**text_inputs)).float()
    text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    logit_scale = float(model.logit_scale.exp().item())

    # Blank gray reference image for zero-image prior gap (SAFE-inspired)
    blank_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    blank_inputs = processor(images=[blank_img], return_tensors="pt")
    blank_feat = _as_tensor(model.get_image_features(**blank_inputs)).float()
    blank_feat = blank_feat / blank_feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    blank_logits = (logit_scale * (blank_feat @ text_feats.T)).cpu().numpy()
    blank_max_log_prob = float(np.log(np.max(_stable_softmax(blank_logits)) + 1e-8))

    gen = torch.Generator().manual_seed(seed)
    all_logits: List[np.ndarray] = []
    all_max_cos: List[np.ndarray] = []
    all_cos_margin: List[np.ndarray] = []
    all_energy: List[np.ndarray] = []
    all_u_vis_ve: List[np.ndarray] = []
    all_u_vcd_kl: List[np.ndarray] = []
    all_u_safe_gap: List[np.ndarray] = []
    all_sharpness: List[float] = []

    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        imgs = [s.image for s in batch]
        for img in imgs:
            all_sharpness.append(compute_image_sharpness(img))

        img_inputs = processor(images=imgs, return_tensors="pt")
        pixel_values = img_inputs["pixel_values"]

        v_clean = _as_tensor(model.get_image_features(pixel_values=pixel_values)).float()
        v_clean = v_clean / v_clean.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        cos_sims = v_clean @ text_feats.T  # [B, C]
        logits = logit_scale * cos_sims
        probs = torch.softmax(logits, dim=-1)

        top2_cos = torch.topk(cos_sims, k=2, dim=-1).values
        max_cos = top2_cos[:, 0]
        cos_margin = top2_cos[:, 0] - top2_cos[:, 1]
        energy = torch.logsumexp(logits, dim=-1)
        safe_gap = torch.log(probs.max(dim=-1).values.clamp(min=1e-8)) - blank_max_log_prob

        # Visual epistemic perturbation drift & VCD KL divergence
        ve_drifts = []
        vcd_kls = []
        for _ in range(num_perturbations):
            noise = torch.randn(pixel_values.shape, generator=gen, dtype=pixel_values.dtype) * noise_std
            v_pert = _as_tensor(model.get_image_features(pixel_values=pixel_values + noise)).float()
            v_pert = v_pert / v_pert.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            cos_drift = 1.0 - (v_clean * v_pert).sum(dim=-1)
            ve_drifts.append(cos_drift)

            pert_logits = logit_scale * (v_pert @ text_feats.T)
            pert_probs = torch.softmax(pert_logits, dim=-1)
            kl = (probs * (torch.log(probs.clamp(min=1e-8)) - torch.log(pert_probs.clamp(min=1e-8)))).sum(dim=-1)
            vcd_kls.append(kl)

        u_vis_ve = torch.stack(ve_drifts, dim=0).mean(dim=0)
        u_vcd_kl = torch.stack(vcd_kls, dim=0).mean(dim=0)

        all_logits.append(logits.cpu().numpy())
        all_max_cos.append(max_cos.cpu().numpy())
        all_cos_margin.append(cos_margin.cpu().numpy())
        all_energy.append(energy.cpu().numpy())
        all_u_vis_ve.append(u_vis_ve.cpu().numpy())
        all_u_vcd_kl.append(u_vcd_kl.cpu().numpy())
        all_u_safe_gap.append(safe_gap.cpu().numpy())

    logits_arr = np.concatenate(all_logits, axis=0).astype(np.float64)
    probs_arr = _stable_softmax(logits_arr)
    preds = probs_arr.argmax(axis=1).astype(np.int64)
    max_prob = probs_arr.max(axis=1).astype(np.float64)
    entropy = -np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-8, 1.0)), axis=1)

    y_true = np.asarray([s.true_label for s in samples], dtype=np.int64)
    is_answerable = np.asarray([s.is_answerable for s in samples], dtype=np.float64)
    is_vis_rel = np.asarray([s.is_visually_reliable for s in samples], dtype=np.float64)
    is_correct = ((preds == y_true) & (is_answerable > 0.5)).astype(np.float64)

    return {
        "sample_ids": np.asarray([s.sample_id for s in samples]),
        "regimes": np.asarray([s.regime for s in samples]),
        "y_true": y_true,
        "preds": preds,
        "logits": logits_arr,
        "raw_probs": probs_arr,
        "max_prob": max_prob,
        "logit_entropy": entropy,
        "max_cos_sim": np.concatenate(all_max_cos, axis=0).astype(np.float64),
        "cos_sim_margin": np.concatenate(all_cos_margin, axis=0).astype(np.float64),
        "energy": np.concatenate(all_energy, axis=0).astype(np.float64),
        "u_visual_ve": np.concatenate(all_u_vis_ve, axis=0).astype(np.float64),
        "u_vcd_kl": np.concatenate(all_u_vcd_kl, axis=0).astype(np.float64),
        "u_safe_gap": np.concatenate(all_u_safe_gap, axis=0).astype(np.float64),
        "img_sharpness": np.asarray(all_sharpness, dtype=np.float64),
        "is_visually_reliable": is_vis_rel,
        "is_answerable": is_answerable,
        "is_correct": is_correct,
    }


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _pack_features(sig: Dict[str, np.ndarray], keys: Sequence[str], temp_max_prob: Optional[np.ndarray] = None) -> np.ndarray:
    cols = []
    for k in keys:
        if k == "temp_max_prob":
            if temp_max_prob is None:
                raise ValueError("temp_max_prob requested but not provided.")
            cols.append(temp_max_prob)
        else:
            cols.append(sig[k])
    return np.column_stack(cols).astype(np.float64)


def evaluate_natural_vlm_splits(
    cal: Dict[str, np.ndarray],
    val: Dict[str, np.ndarray],
    test: Dict[str, np.ndarray],
    conformal_alpha: float = 0.10,
    human_capacity: float = 0.22,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Zero-leakage evaluation of TemperatureScaler, SplitConformalLAC, decoupled
    cal-fitted oversight probes, and 4-way AgentX Headroom routing on natural-image
    VLM telemetry (`cal`, `val`, `test`).
    """
    hr_cfg = HeadroomConfig(human_capacity=human_capacity)

    # 1. Fit TemperatureScaler strictly on answerable `val` logits
    val_ans_mask = val["is_answerable"] > 0.5
    cal_ans_mask = cal["is_answerable"] > 0.5
    test_ans_mask = test["is_answerable"] > 0.5

    temp_scaler = TemperatureScaler()
    val_nll_before = temp_scaler.nll(val["logits"][val_ans_mask], val["y_true"][val_ans_mask], temperature=1.0)
    t_opt = temp_scaler.fit(val["logits"][val_ans_mask], val["y_true"][val_ans_mask])
    val_nll_after = temp_scaler.nll(val["logits"][val_ans_mask], val["y_true"][val_ans_mask])

    test_nll_before = temp_scaler.nll(test["logits"][test_ans_mask], test["y_true"][test_ans_mask], temperature=1.0)
    test_nll_after = temp_scaler.nll(test["logits"][test_ans_mask], test["y_true"][test_ans_mask])

    cal_temp_probs = temp_scaler.predict_proba(cal["logits"])
    val_temp_probs = temp_scaler.predict_proba(val["logits"])
    test_temp_probs = temp_scaler.predict_proba(test["logits"])

    cal_temp_conf = cal_temp_probs.max(axis=1)
    val_temp_conf = val_temp_probs.max(axis=1)
    test_temp_conf = test_temp_probs.max(axis=1)

    # 2. SplitConformalLAC calibrated strictly on answerable `cal`, evaluated on `test`
    cp_raw = SplitConformalLAC(alpha=conformal_alpha)
    cp_raw.calibrate(cal["raw_probs"][cal_ans_mask], cal["y_true"][cal_ans_mask])
    cp_raw_all = cp_raw.evaluate(test["raw_probs"][test_ans_mask], test["y_true"][test_ans_mask])

    cp_temp = SplitConformalLAC(alpha=conformal_alpha)
    cp_temp.calibrate(cal_temp_probs[cal_ans_mask], cal["y_true"][cal_ans_mask])
    cp_temp_all = cp_temp.evaluate(test_temp_probs[test_ans_mask], test["y_true"][test_ans_mask])

    test_clean_mask = test["regimes"] == "clean"
    test_deg_mask = test["regimes"] == "degraded_occluded"
    cp_temp_clean = cp_temp.evaluate(test_temp_probs[test_clean_mask], test["y_true"][test_clean_mask])
    cp_temp_deg = cp_temp.evaluate(test_temp_probs[test_deg_mask], test["y_true"][test_deg_mask])

    # 3. Decoupled oversight probes fitted strictly on `cal`
    vis_keys = ("img_sharpness", "u_visual_ve", "u_vcd_kl", "max_cos_sim", "max_prob")
    ans_keys = ("max_cos_sim", "energy", "cos_sim_margin", "logit_entropy", "u_safe_gap", "max_prob")
    cor_keys = (
        "temp_max_prob",
        "logit_entropy",
        "max_cos_sim",
        "cos_sim_margin",
        "energy",
        "u_visual_ve",
        "u_vcd_kl",
        "u_safe_gap",
        "img_sharpness",
    )

    def _fit_probe(x_cal: np.ndarray, y_cal: np.ndarray) -> Pipeline:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ]
        )
        pipe.fit(x_cal, y_cal.astype(np.int64))
        return pipe

    vis_probe = _fit_probe(_pack_features(cal, vis_keys), cal["is_visually_reliable"])
    ans_probe = _fit_probe(_pack_features(cal, ans_keys), cal["is_answerable"])
    cor_probe = _fit_probe(_pack_features(cal, cor_keys, cal_temp_conf), cal["is_correct"])

    p_vis_val = vis_probe.predict_proba(_pack_features(val, vis_keys))[:, 1]
    p_ans_val = ans_probe.predict_proba(_pack_features(val, ans_keys))[:, 1]
    p_cor_val = cor_probe.predict_proba(_pack_features(val, cor_keys, val_temp_conf))[:, 1]

    p_vis_test = vis_probe.predict_proba(_pack_features(test, vis_keys))[:, 1]
    p_ans_test = ans_probe.predict_proba(_pack_features(test, ans_keys))[:, 1]
    p_cor_test = cor_probe.predict_proba(_pack_features(test, cor_keys, test_temp_conf))[:, 1]

    # 4. Headroom val-only rate selection (frozen r*_val -> applied to test)
    val_sel_raw = select_headroom_rate_on_val(1.0 - val["max_prob"], val["is_correct"], hr_cfg)
    val_sel_temp = select_headroom_rate_on_val(1.0 - val_temp_conf, val["is_correct"], hr_cfg)
    val_sel_ov = select_headroom_rate_on_val(1.0 - p_cor_val, val["is_correct"], hr_cfg)

    val_selected_rates = {
        "raw_softmax": float(val_sel_raw["r_star_val"]),
        "temp_scaled_softmax": float(val_sel_temp["r_star_val"]),
        "oversight_vlm": float(val_sel_ov["r_star_val"]),
    }

    hr_test_raw = evaluate_headroom_at_rate(
        1.0 - test["max_prob"], test["is_correct"], val_selected_rates["raw_softmax"], hr_cfg
    )
    hr_test_temp = evaluate_headroom_at_rate(
        1.0 - test_temp_conf, test["is_correct"], val_selected_rates["temp_scaled_softmax"], hr_cfg
    )
    hr_test_ov = evaluate_headroom_at_rate(
        1.0 - p_cor_test, test["is_correct"], val_selected_rates["oversight_vlm"], hr_cfg
    )

    # Diagnostic post-hoc sweep on test (clearly labeled diagnostic only, never used for selection)
    hr_diag_curve = sweep_headroom_curve(1.0 - p_cor_test, test["is_correct"], hr_cfg)

    # 5. Paired bootstrap 95% CIs on full held-out test (all regimes)
    bootstrap = paired_bootstrap_ci(
        is_correct=test["is_correct"],
        raw_conf=test["max_prob"],
        temp_conf=test_temp_conf,
        oversight_conf=p_cor_test,
        val_selected_rates=val_selected_rates,
        hr_cfg=hr_cfg,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    # 6. 4-Way AgentX router thresholds tuned strictly on `val`, applied to `test`
    router_cfg = tune_router_thresholds_on_val(
        p_visual_val=p_vis_val,
        p_answerable_val=p_ans_val,
        p_correct_val=p_cor_val,
        y_visual_val=val["is_visually_reliable"],
        y_answerable_val=val["is_answerable"],
        y_correct_val=val["is_correct"],
        escalation_budget=human_capacity,
    )
    test_routing = route_agentx_decisions(
        p_visual_reliable=p_vis_test,
        p_answerable=p_ans_test,
        p_correct=p_cor_test,
        escalation_budget=human_capacity,
        visual_thresh=float(router_cfg["visual_thresh"]),
        answerable_thresh=float(router_cfg["answerable_thresh"]),
        escalate_thresh=float(router_cfg["escalate_thresh"]),
    )

    decisions = np.asarray([r["decision"] for r in test_routing])
    action_names = ("AUTO_ACT", "ESCALATE_TO_HUMAN", "REQUEST_BETTER_VIEW", "ABSTAIN")
    decision_counts = {a: int(np.sum(decisions == a)) for a in action_names}

    per_regime_routing: Dict[str, Dict[str, int]] = {}
    per_regime_accuracy: Dict[str, Optional[float]] = {}
    for reg in NATURAL_REGIMES:
        rmask = test["regimes"] == reg
        per_regime_routing[reg] = {a: int(np.sum(decisions[rmask] == a)) for a in action_names}
        if reg == "unsolvable_ood":
            per_regime_accuracy[reg] = None
        else:
            per_regime_accuracy[reg] = round(float(test["is_correct"][rmask].mean()), 4)

    auto_mask = decisions == "AUTO_ACT"
    auto_count = int(auto_mask.sum())
    auto_acc = round(float(test["is_correct"][auto_mask].mean()), 4) if auto_count > 0 else None

    ood_mask = test["regimes"] == "unsolvable_ood"
    ood_abstain_recall = round(float(np.mean(decisions[ood_mask] == "ABSTAIN")), 4)
    deg_view_recall = round(float(np.mean(decisions[test_deg_mask] == "REQUEST_BETTER_VIEW")), 4)

    # Answerable-only calibration metrics (standard multi-class calibration view)
    _, _, aurc_raw_ans = compute_risk_coverage_curve(test["max_prob"][test_ans_mask], test["is_correct"][test_ans_mask])
    _, _, aurc_temp_ans = compute_risk_coverage_curve(test_temp_conf[test_ans_mask], test["is_correct"][test_ans_mask])
    _, _, aurc_ov_ans = compute_risk_coverage_curve(p_cor_test[test_ans_mask], test["is_correct"][test_ans_mask])

    # All-regime metrics (includes OOD unanswerable where forced prediction is wrong)
    _, _, aurc_raw_all = compute_risk_coverage_curve(test["max_prob"], test["is_correct"])
    _, _, aurc_temp_all = compute_risk_coverage_curve(test_temp_conf, test["is_correct"])
    _, _, aurc_ov_all = compute_risk_coverage_curve(p_cor_test, test["is_correct"])

    return {
        "temperature_scaling": {
            "fitted_on": "val_answerable",
            "t_opt": round(float(t_opt), 4),
            "val_nll_before": round(float(val_nll_before), 4),
            "val_nll_after": round(float(val_nll_after), 4),
            "test_nll_before": round(float(test_nll_before), 4),
            "test_nll_after": round(float(test_nll_after), 4),
        },
        "answerable_only_metrics": {
            "n_test_answerable": int(test_ans_mask.sum()),
            "zero_shot_accuracy_answerable": round(float(test["is_correct"][test_ans_mask].mean()), 4),
            "clean_accuracy": per_regime_accuracy["clean"],
            "degraded_occluded_accuracy": per_regime_accuracy["degraded_occluded"],
            "raw_softmax": {
                "auroc": round(_safe_auroc(test["is_correct"][test_ans_mask], test["max_prob"][test_ans_mask]), 4),
                "ece": round(compute_ece(test["max_prob"][test_ans_mask], test["is_correct"][test_ans_mask]), 4),
                "aurc": round(float(aurc_raw_ans), 4),
            },
            "temp_scaled_softmax": {
                "auroc": round(_safe_auroc(test["is_correct"][test_ans_mask], test_temp_conf[test_ans_mask]), 4),
                "ece": round(compute_ece(test_temp_conf[test_ans_mask], test["is_correct"][test_ans_mask]), 4),
                "aurc": round(float(aurc_temp_ans), 4),
            },
            "oversight_probe": {
                "auroc": round(_safe_auroc(test["is_correct"][test_ans_mask], p_cor_test[test_ans_mask]), 4),
                "ece": round(compute_ece(p_cor_test[test_ans_mask], test["is_correct"][test_ans_mask]), 4),
                "aurc": round(float(aurc_ov_ans), 4),
            },
        },
        "all_regime_metrics": {
            "n_test_total": int(len(test["is_correct"])),
            "overall_forced_accuracy": round(float(test["is_correct"].mean()), 4),
            "raw_softmax": {
                "auroc": round(_safe_auroc(test["is_correct"], test["max_prob"]), 4),
                "ece": round(compute_ece(test["max_prob"], test["is_correct"]), 4),
                "aurc": round(float(aurc_raw_all), 4),
                "val_selected_headroom": hr_test_raw,
            },
            "temp_scaled_softmax": {
                "auroc": round(_safe_auroc(test["is_correct"], test_temp_conf), 4),
                "ece": round(compute_ece(test_temp_conf, test["is_correct"]), 4),
                "aurc": round(float(aurc_temp_all), 4),
                "val_selected_headroom": hr_test_temp,
            },
            "oversight_probe": {
                "auroc": round(_safe_auroc(test["is_correct"], p_cor_test), 4),
                "ece": round(compute_ece(p_cor_test, test["is_correct"]), 4),
                "aurc": round(float(aurc_ov_all), 4),
                "val_selected_headroom": hr_test_ov,
            },
        },
        "conformal_lac": {
            "alpha": conformal_alpha,
            "target_coverage": round(1.0 - conformal_alpha, 4),
            "raw_softmax": {
                "q_hat_cal": round(float(cp_raw_all.q_hat), 4),
                "empirical_coverage": round(float(cp_raw_all.empirical_coverage), 4),
                "avg_set_size": round(float(cp_raw_all.avg_set_size), 4),
                "singleton_rate": round(float(cp_raw_all.singleton_rate), 4),
                "uacc": round(float(cp_raw_all.uacc), 4),
            },
            "temp_scaled_softmax": {
                "q_hat_cal": round(float(cp_temp_all.q_hat), 4),
                "empirical_coverage": round(float(cp_temp_all.empirical_coverage), 4),
                "avg_set_size": round(float(cp_temp_all.avg_set_size), 4),
                "singleton_rate": round(float(cp_temp_all.singleton_rate), 4),
                "uacc": round(float(cp_temp_all.uacc), 4),
                "clean_subset_coverage": round(float(cp_temp_clean.empirical_coverage), 4),
                "clean_subset_avg_set_size": round(float(cp_temp_clean.avg_set_size), 4),
                "degraded_subset_coverage": round(float(cp_temp_deg.empirical_coverage), 4),
                "degraded_subset_avg_set_size": round(float(cp_temp_deg.avg_set_size), 4),
            },
        },
        "decoupled_detection": {
            "visual_reliability_auroc": round(_safe_auroc(test["is_visually_reliable"], p_vis_test), 4),
            "answerability_ood_auroc": round(_safe_auroc(test["is_answerable"], p_ans_test), 4),
            "clean_vs_ood_auroc": round(
                _safe_auroc(
                    test["is_answerable"][test_clean_mask | ood_mask],
                    p_ans_test[test_clean_mask | ood_mask],
                ),
                4,
            ),
            "raw_max_cos_sim_ood_auroc": round(_safe_auroc(test["is_answerable"], test["max_cos_sim"]), 4),
            "raw_sharpness_visual_auroc": round(_safe_auroc(test["is_visually_reliable"], test["img_sharpness"]), 4),
        },
        "agentx_routing": {
            "human_capacity_budget": human_capacity,
            "val_tuned_thresholds": router_cfg,
            "decision_counts": decision_counts,
            "per_regime_routing": per_regime_routing,
            "auto_act_count": auto_count,
            "auto_act_rate": round(float(auto_count / max(1, len(decisions))), 4),
            "auto_act_accuracy": auto_acc,
            "ood_abstain_recall": ood_abstain_recall,
            "degraded_request_view_recall": deg_view_recall,
        },
        "headroom_diagnostic_test_curve": {
            "note": "Post-hoc diagnostic sweep on test (NOT used for operating-point selection).",
            "zero_oversight_safety": hr_diag_curve["zero_oversight_safety"],
            "post_hoc_peak_safety": hr_diag_curve["peak_realized_safety"],
            "post_hoc_peak_rate": hr_diag_curve["optimal_escalation_rate"],
            "full_escalation_safety": hr_diag_curve["full_escalation_safety"],
        },
        "paired_bootstrap_95ci": bootstrap,
    }


def run_natural_vlm_eval(
    output_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    n_clean_per_split: int = 120,
    n_degraded_per_split: int = 60,
    n_ood_per_split: int = 60,
    batch_size: int = 32,
    num_perturbations: int = 2,
    conformal_alpha: float = 0.10,
    human_capacity: float = 0.22,
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> Dict[str, object]:
    """End-to-end real pretrained HuggingFace VLM evaluation on real natural images (CPU)."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from transformers import CLIPModel, CLIPProcessor

    t0 = time.perf_counter()
    class_names, splits, split_digest = load_real_natural_splits(
        n_clean_per_split=n_clean_per_split,
        n_degraded_per_split=n_degraded_per_split,
        n_ood_per_split=n_ood_per_split,
        seed=seed,
    )
    t_data = time.perf_counter() - t0

    t1 = time.perf_counter()
    model = CLIPModel.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    total_params = int(sum(p.numel() for p in model.parameters()))
    t_model = time.perf_counter() - t1

    t2 = time.perf_counter()
    cal_sig = extract_dual_uncertainty_natural(
        model, processor, splits["cal"], class_names,
        batch_size=batch_size, num_perturbations=num_perturbations, seed=seed + 1,
    )
    val_sig = extract_dual_uncertainty_natural(
        model, processor, splits["val"], class_names,
        batch_size=batch_size, num_perturbations=num_perturbations, seed=seed + 2,
    )
    test_sig = extract_dual_uncertainty_natural(
        model, processor, splits["test"], class_names,
        batch_size=batch_size, num_perturbations=num_perturbations, seed=seed + 3,
    )
    t_infer = time.perf_counter() - t2

    eval_res = evaluate_natural_vlm_splits(
        cal=cal_sig,
        val=val_sig,
        test=test_sig,
        conformal_alpha=conformal_alpha,
        human_capacity=human_capacity,
        n_bootstrap=n_bootstrap,
        seed=42,
    )
    total_wall = time.perf_counter() - t0

    artifact: Dict[str, object] = {
        "meta": {
            "evaluation": "Natural-Image Pretrained HuggingFace VLM Oversight Evaluation",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "model_params": total_params,
            "device": "cpu",
            "in_domain_dataset": IN_DOMAIN_DATASET,
            "num_classes": len(class_names),
            "ood_dataset": OOD_DATASET,
            "splits": {
                "cal": len(splits["cal"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
                "per_split_breakdown": {
                    "clean": n_clean_per_split,
                    "degraded_occluded": n_degraded_per_split,
                    "unsolvable_ood": n_ood_per_split,
                },
            },
            "split_disjoint_digest": split_digest,
            "seed": seed,
            "runtime_seconds": {
                "data_load": round(t_data, 2),
                "model_load": round(t_model, 2),
                "cpu_inference": round(t_infer, 2),
                "total_wall": round(total_wall, 2),
            },
            "honest_scope": (
                "CPU zero-shot inference, post-hoc calibration (TemperatureScaler), "
                "distribution-free SplitConformalLAC, cal-fitted decoupled oversight probes, "
                "and analytical 4-way AgentX Headroom routing on a compact pretrained "
                "dual-encoder VLM (23.45M params, YFCC15M). Not multi-B generative VLM "
                "pretraining and not human-subject validation."
            ),
            "honest_limitations": [
                "Dual-encoder CLIP evaluates closed-set zero-shot image-text prompts (37 breeds) rather than open-ended free-form VQA generation.",
                "degraded_occluded applies synthetic photographic blur/exposure/occlusion transforms to real photographs rather than naturally collected low-quality camera captures.",
                "unsolvable_ood uses cross-domain plant-leaf photographs (AI-Lab-Makerere/beans) against pet prompts, which is easier to separate via cosine similarity than near-OOD unseen animal breeds.",
                "Headroom human-fatigue safety curves use analytical hardcoded fatigue parameters (no human-subject trials).",
            ],
        },
        **eval_res,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pretrained HF VLM oversight evaluation on real natural images.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", default="artifacts/natural_vlm_eval.json")
    parser.add_argument("--n-clean", type=int, default=120)
    parser.add_argument("--n-degraded", type=int, default=60)
    parser.add_argument("--n-ood", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    res = run_natural_vlm_eval(
        output_path=Path(args.output),
        model_id=args.model_id,
        n_clean_per_split=args.n_clean,
        n_degraded_per_split=args.n_degraded,
        n_ood_per_split=args.n_ood,
        batch_size=args.batch_size,
    )
    print(json.dumps({"meta": res["meta"], "temperature_scaling": res["temperature_scaling"], "answerable_only_metrics": res["answerable_only_metrics"], "all_regime_metrics": res["all_regime_metrics"], "conformal_lac": res["conformal_lac"], "decoupled_detection": res["decoupled_detection"], "agentx_routing": res["agentx_routing"]}, indent=2))


if __name__ == "__main__":
    main()
