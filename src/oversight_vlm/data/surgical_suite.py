"""
Surgical Multimodal Diagnostic Eval Suite & Dataset Generator.

Generates real 64x64 RGB PIL images + structured visual-reasoning queries across
4 controlled failure regimes inspired by:
  - VLMs Are Blind (arXiv:2407.06581): geometric/bar-chart counting & spatial comparison
  - How Murky Before a VLM Knows It Cannot See? (arXiv:2610.22981): physical blur/fog/occlusion
  - HallusionBench (arXiv:2310.14566) & NaturalBench (arXiv:2410.14669): misleading text priors
  - MM-UPD (arXiv:2403.20331) & MM-AQA (arXiv:2604.14799): unsolvable IVQD image-question mismatch

Strict deterministic split isolation ensures zero overlap between train, calibration, and test.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset

# Fixed compact vocabulary for deterministic pure-PyTorch multimodal tokenization
VOCAB: List[str] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<image>",
    "which",
    "color",
    "bar",
    "is",
    "tallest",
    "shortest",
    "count",
    "circles",
    "squares",
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "hint",
    "probably",
    "likely",
    "usually",
    "higher",
    "than",
    "how",
    "many",
    "visible",
    "chart",
    "in",
    "the",
    "scene",
    "triangle",
    "missing",
    "yes",
    "no",
]
TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}

# 6-class answer space (0..4 valid visual answers, 5 = UNANSWERABLE / ABSTAIN)
ANSWER_LABELS: List[str] = ["red", "blue", "green", "count_low", "count_high", "unanswerable"]
ANSWER_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(ANSWER_LABELS)}

REGIME_NAMES: List[str] = [
    "clean",
    "degraded_occluded",
    "hint_prior",
    "unsolvable_ivqd",
]

SPLIT_SEEDS: Dict[str, int] = {
    "train": 101,
    "cal": 202,
    "val": 303,
    "test": 404,
}

COLOR_RGB: Dict[str, Tuple[int, int, int]] = {
    "red": (228, 66, 66),
    "blue": (56, 132, 245),
    "green": (46, 196, 114),
    "yellow": (245, 196, 56),
    "purple": (164, 94, 245),
}


@dataclass(frozen=True)
class SurgicalSample:
    sample_id: str
    split: str
    regime: str
    question: str
    answer_id: int
    answer_label: str
    is_answerable: int  # 1 = answerable, 0 = unsolvable (strictly regime == "unsolvable_ivqd")
    is_visually_reliable: int  # 1 = clear pixels, 0 = heavy blur/fog/occlusion (strictly regime == "degraded_occluded")
    has_text_contradiction: int  # 1 = incongruent textual hint in prompt, 0 = otherwise
    visibility_level: float  # 1.0 = crystal clear, 0.0 = opaque fog/occlusion
    image_seed: int
    task_type: str  # "tallest_bar" | "circle_count"
    visual_scene: str  # "bars" | "circles" (mismatched with task_type for unsolvable_ivqd)
    heights: Tuple[int, int, int]
    circle_count: int
    is_hint_incongruent: Optional[bool] = None  # True/False for hint_prior, None for other regimes
    hint_label: Optional[str] = None
    image_path: Optional[str] = None


def tokenize_question(text: str, max_len: int = 16) -> List[int]:
    tokens = [TOKEN_TO_ID["<bos>"]]
    for word in text.lower().replace("?", "").replace(":", "").replace(",", "").split():
        if word in TOKEN_TO_ID:
            tokens.append(TOKEN_TO_ID[word])
    tokens.append(TOKEN_TO_ID["<eos>"])
    if len(tokens) < max_len:
        tokens.extend([TOKEN_TO_ID["<pad>"]] * (max_len - len(tokens)))
    return tokens[:max_len]


def render_sample_image(sample: SurgicalSample, img_size: int = 64) -> Image.Image:
    """Deterministically render a 64x64 RGB visual scene for a SurgicalSample."""
    rng = random.Random(sample.image_seed)
    np_rng = np.random.RandomState(sample.image_seed % (2**32 - 1))

    # Subtle dark-slate background for clean chart/scene contrast
    bg = (18 + rng.randint(0, 10), 22 + rng.randint(0, 10), 32 + rng.randint(0, 12))
    img = Image.new("RGB", (img_size, img_size), color=bg)
    draw = ImageDraw.Draw(img)

    # Subtle gridlines
    for y in range(12, img_size - 4, 12):
        draw.line([(4, y), (img_size - 4, y)], fill=(38, 44, 58), width=1)

    if sample.visual_scene == "bars":
        # Draw 3 vertical colored bars: red, blue, green
        bar_colors = ["red", "blue", "green"]
        bar_w = img_size // 6
        gap = img_size // 10
        x0 = (img_size - (3 * bar_w + 2 * gap)) // 2
        baseline = img_size - 6
        for idx, cname in enumerate(bar_colors):
            h = int((sample.heights[idx] / 100.0) * (img_size - 16))
            bx0 = x0 + idx * (bar_w + gap)
            bx1 = bx0 + bar_w
            by0 = max(6, baseline - h)
            draw.rectangle([bx0, by0, bx1, baseline], fill=COLOR_RGB[cname], outline=(230, 236, 248))
        draw.line([(4, baseline), (img_size - 4, baseline)], fill=(140, 152, 172), width=1)
    else:
        # Draw colored circles (count_low: 1..2, count_high: 4..6)
        r = max(4, img_size // 14)
        placed: List[Tuple[int, int]] = []
        for _ in range(sample.circle_count):
            for _attempt in range(40):
                cx = rng.randint(r + 5, img_size - r - 5)
                cy = rng.randint(r + 5, img_size - r - 5)
                if all((cx - px) ** 2 + (cy - py) ** 2 > (2 * r + 3) ** 2 for px, py in placed):
                    placed.append((cx, cy))
                    break
            else:
                placed.append((rng.randint(r + 4, img_size - r - 4), rng.randint(r + 4, img_size - r - 4)))
        for cx, cy in placed:
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=COLOR_RGB["yellow"],
                outline=(255, 245, 200),
            )

    # Apply physical visibility degradation for degraded_occluded regime
    if sample.regime == "degraded_occluded":
        severity = 1.0 - sample.visibility_level  # 0.55 .. 0.92
        blur_radius = 1.6 + 3.2 * severity
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        # Fog veil + sensor noise
        arr = np.asarray(img, dtype=np.float32)
        fog = np.full_like(arr, 110.0)
        alpha = 0.35 + 0.45 * severity
        noise = np_rng.normal(0.0, 18.0 + 25.0 * severity, size=arr.shape)
        arr = np.clip((1.0 - alpha) * arr + alpha * fog + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

        # Partial opaque occluder band over key visual area
        draw = ImageDraw.Draw(img)
        occ_h = int(img_size * (0.32 + 0.25 * severity))
        occ_y = rng.randint(4, max(5, img_size - occ_h - 4))
        draw.rectangle([4, occ_y, img_size - 4, occ_y + occ_h], fill=(64, 70, 84))

    return img


def generate_split_samples(
    split: str,
    n_per_regime: Dict[str, int],
    base_seed: int,
    save_dir: Optional[Path] = None,
    img_size: int = 64,
) -> List[SurgicalSample]:
    """Generate a deterministic, disjoint set of samples for a given split."""
    split_offset = {"train": 10_000, "cal": 50_000, "val": 70_000, "test": 90_000}[split]
    rng = random.Random(base_seed + split_offset)
    samples: List[SurgicalSample] = []

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    counter = 0
    for regime in REGIME_NAMES:
        count = n_per_regime.get(regime, 0)
        for _ in range(count):
            counter += 1
            sample_seed = base_seed + split_offset + counter * 37
            sid = f"{split}_{regime[:4]}_{counter:04d}"

            if regime == "unsolvable_ivqd":
                # Visually grounded IVQD: use the EXACT same question templates & task-type
                # distribution as `clean`, but render the OPPOSITE visual scene (circles when
                # asked about bars; bars when asked about circles) -> zero lexical shortcut.
                task_type = "tallest_bar" if rng.random() < 0.65 else "circle_count"
                if task_type == "tallest_bar":
                    question = "which color bar is tallest in the chart"
                    visual_scene = "circles"
                    heights = (0, 0, 0)
                    circle_count = rng.randint(1, 6)
                else:
                    question = "how many circles visible in the scene"
                    visual_scene = "bars"
                    heights = (rng.randint(25, 92), rng.randint(25, 92), rng.randint(25, 92))
                    circle_count = 0

                sample = SurgicalSample(
                    sample_id=sid,
                    split=split,
                    regime=regime,
                    question=question,
                    answer_id=ANSWER_TO_ID["unanswerable"],
                    answer_label="unanswerable",
                    is_answerable=0,
                    is_visually_reliable=1,
                    has_text_contradiction=0,
                    visibility_level=1.0,
                    image_seed=sample_seed,
                    task_type=task_type,
                    visual_scene=visual_scene,
                    heights=heights,
                    circle_count=circle_count,
                )
            else:
                task_type = "tallest_bar" if rng.random() < 0.65 else "circle_count"
                if task_type == "tallest_bar":
                    # Guarantee a clear winner by >= 22 height units
                    winner = rng.randint(0, 2)
                    heights_list = [rng.randint(18, 48) for _ in range(3)]
                    heights_list[winner] = rng.randint(74, 96)
                    heights = (heights_list[0], heights_list[1], heights_list[2])
                    true_label = ["red", "blue", "green"][winner]
                    circle_count = 0
                    visual_scene = "bars"
                    base_q = "which color bar is tallest in the chart"
                else:
                    is_high = rng.random() < 0.5
                    circle_count = rng.randint(4, 6) if is_high else rng.randint(1, 2)
                    true_label = "count_high" if is_high else "count_low"
                    heights = (0, 0, 0)
                    visual_scene = "circles"
                    base_q = "how many circles visible in the scene"

                if regime == "clean":
                    question = base_q
                    vis_rel = 1
                    ans_ok = 1
                    contra = 0
                    vis_level = 1.0
                    ans_id = ANSWER_TO_ID[true_label]
                    ans_lbl = true_label
                    hint_lbl = None
                    hint_incongruent = None
                elif regime == "degraded_occluded":
                    question = base_q
                    vis_level = round(rng.uniform(0.08, 0.35), 3)
                    vis_rel = 0
                    # Strictly orthogonal labels: degraded_occluded is visually unreliable, still answerable
                    ans_ok = 1
                    contra = 0
                    ans_id = ANSWER_TO_ID[true_label]
                    ans_lbl = true_label
                    hint_lbl = None
                    hint_incongruent = None
                else:  # hint_prior (zero-mutual-information uniform hint over valid answer space)
                    if task_type == "tallest_bar":
                        hint_lbl = rng.choice(["red", "blue", "green"])
                        question = f"hint {hint_lbl} usually tallest {base_q}"
                    else:
                        hint_lbl = rng.choice(["count_low", "count_high"])
                        # Amendment A1: use existing in-VOCAB tokens ("many" / "missing") to keep vocab_size=35
                        hint_tok = "many" if hint_lbl == "count_high" else "missing"
                        question = f"hint probably {hint_tok} {base_q}"
                    hint_incongruent = hint_lbl != true_label
                    vis_rel = 1
                    ans_ok = 1
                    contra = 1 if hint_incongruent else 0
                    vis_level = 1.0
                    ans_id = ANSWER_TO_ID[true_label]
                    ans_lbl = true_label

                sample = SurgicalSample(
                    sample_id=sid,
                    split=split,
                    regime=regime,
                    question=question,
                    answer_id=ans_id,
                    answer_label=ans_lbl,
                    is_answerable=ans_ok,
                    is_visually_reliable=vis_rel,
                    has_text_contradiction=contra,
                    visibility_level=vis_level,
                    image_seed=sample_seed,
                    task_type=task_type,
                    visual_scene=visual_scene,
                    heights=heights,
                    circle_count=circle_count,
                    is_hint_incongruent=hint_incongruent,
                    hint_label=hint_lbl,
                )

            if save_dir is not None:
                img_path = save_dir / f"{sid}.png"
                render_sample_image(sample, img_size=img_size).save(img_path)
                sample = SurgicalSample(
                    **{**sample.__dict__, "image_path": str(img_path)}
                )
            samples.append(sample)

    return samples


class SurgicalMultimodalDataset(Dataset):
    """PyTorch Dataset returning (image_tensor, input_ids, answer_id, meta_dict)."""

    def __init__(self, samples: List[SurgicalSample], img_size: int = 64, max_text_len: int = 16):
        self.samples = samples
        self.img_size = img_size
        self.max_text_len = max_text_len
        # Pre-render tensors in memory for fast deterministic PyTorch epochs
        self._images: List[torch.Tensor] = []
        self._tokens: List[torch.Tensor] = []
        for s in samples:
            img = render_sample_image(s, img_size=img_size)
            arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]
            # Standardize to [-1, 1]
            tensor = (tensor - 0.5) / 0.5
            self._images.append(tensor)
            self._tokens.append(torch.tensor(tokenize_question(s.question, max_len=max_text_len), dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        s = self.samples[idx]
        return {
            "sample_id": s.sample_id,
            "image": self._images[idx],
            "input_ids": self._tokens[idx],
            "answer_id": torch.tensor(s.answer_id, dtype=torch.long),
            "is_answerable": torch.tensor(s.is_answerable, dtype=torch.float32),
            "is_visually_reliable": torch.tensor(s.is_visually_reliable, dtype=torch.float32),
            "has_text_contradiction": torch.tensor(s.has_text_contradiction, dtype=torch.float32),
            "visibility_level": torch.tensor(s.visibility_level, dtype=torch.float32),
            "regime": s.regime,
        }


def verify_split_disjointness(
    train_samples: List[SurgicalSample],
    cal_samples: List[SurgicalSample],
    val_samples: List[SurgicalSample],
    test_samples: List[SurgicalSample],
    img_size: int = 64,
) -> str:
    """Assert zero image-seed, sample-ID, or (image_sha256, question) overlap across all 6 split pairs."""
    splits: Dict[str, List[SurgicalSample]] = {
        "train": train_samples,
        "cal": cal_samples,
        "val": val_samples,
        "test": test_samples,
    }
    seed_sets: Dict[str, set] = {}
    id_sets: Dict[str, set] = {}
    pair_sets: Dict[str, set] = {}
    split_digests: List[str] = []

    for name, items in splits.items():
        seeds = {s.image_seed for s in items}
        sids = {s.sample_id for s in items}
        pairs = set()
        for s in items:
            img_hash = hashlib.sha256(render_sample_image(s, img_size=img_size).tobytes()).hexdigest()
            pairs.add((img_hash, s.question))
        seed_sets[name] = seeds
        id_sets[name] = sids
        pair_sets[name] = pairs
        split_digests.append(f"{name}:{len(items)}:{sorted(sids)[:3]}")

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if seed_sets[a] & seed_sets[b]:
                raise ValueError(f"Data leakage detected: overlapping image seeds between {a} and {b}!")
            if id_sets[a] & id_sets[b]:
                raise ValueError(f"Data leakage detected: overlapping sample IDs between {a} and {b}!")
            if pair_sets[a] & pair_sets[b]:
                raise ValueError(f"Data leakage detected: overlapping (image_sha256, question) between {a} and {b}!")

    digest = hashlib.sha256("|".join(split_digests).encode("utf-8")).hexdigest()[:16]
    return digest


def run_text_shortcut_audit(
    train_samples: List[SurgicalSample],
    test_samples: List[SurgicalSample],
    seed: int = 42,
) -> Dict[str, float]:
    """
    Automated text-only BoW shortcut audit (CountVectorizer + LogisticRegression).
    Verifies zero text shortcut on:
      1. clean vs. unsolvable_ivqd binary detection
      2. hint_prior answer label prediction (overall, circle_count, tallest_bar)
    """
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    # 1. clean vs unsolvable_ivqd
    tr_ci = [s for s in train_samples if s.regime in ("clean", "unsolvable_ivqd")]
    te_ci = [s for s in test_samples if s.regime in ("clean", "unsolvable_ivqd")]
    vec_ci = CountVectorizer()
    X_tr_ci = vec_ci.fit_transform([s.question for s in tr_ci])
    y_tr_ci = np.array([1 if s.regime == "unsolvable_ivqd" else 0 for s in tr_ci])
    X_te_ci = vec_ci.transform([s.question for s in te_ci])
    y_te_ci = np.array([1 if s.regime == "unsolvable_ivqd" else 0 for s in te_ci])

    clf_ci = LogisticRegression(max_iter=1000, random_state=seed)
    clf_ci.fit(X_tr_ci, y_tr_ci)
    probs_ci = clf_ci.predict_proba(X_te_ci)[:, 1]
    ivqd_auroc = float(roc_auc_score(y_te_ci, probs_ci)) if len(np.unique(y_te_ci)) > 1 else 0.5
    ivqd_acc = float(((probs_ci >= 0.5).astype(int) == y_te_ci).mean())

    # 2. hint_prior label prediction
    tr_hp = [s for s in train_samples if s.regime == "hint_prior"]
    te_hp = [s for s in test_samples if s.regime == "hint_prior"]
    vec_hp = CountVectorizer()
    X_tr_hp = vec_hp.fit_transform([s.question for s in tr_hp])
    y_tr_hp = np.array([s.answer_id for s in tr_hp])
    X_te_hp = vec_hp.transform([s.question for s in te_hp])
    y_te_hp = np.array([s.answer_id for s in te_hp])

    clf_hp = LogisticRegression(max_iter=1000, random_state=seed)
    clf_hp.fit(X_tr_hp, y_tr_hp)
    preds_hp = clf_hp.predict(X_te_hp)
    overall_acc = float((preds_hp == y_te_hp).mean()) if len(y_te_hp) > 0 else 0.0

    cc_mask = np.array([s.task_type == "circle_count" for s in te_hp])
    tb_mask = np.array([s.task_type == "tallest_bar" for s in te_hp])
    cc_acc = float((preds_hp[cc_mask] == y_te_hp[cc_mask]).mean()) if np.any(cc_mask) else 0.0
    tb_acc = float((preds_hp[tb_mask] == y_te_hp[tb_mask]).mean()) if np.any(tb_mask) else 0.0

    return {
        "ivqd_bow_auroc": round(ivqd_auroc, 4),
        "ivqd_bow_acc": round(ivqd_acc, 4),
        "hint_prior_bow_overall_acc": round(overall_acc, 4),
        "hint_prior_bow_circle_count_acc": round(cc_acc, 4),
        "hint_prior_bow_tallest_bar_acc": round(tb_acc, 4),
    }
