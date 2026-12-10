"""
Pure-PyTorch NanoVLM Architecture (SigLIP-style ViT + PixelShuffle Projector + Causal Multimodal Transformer).

Implements core mechanisms from:
  - huggingface/nanoVLM & SmolVLM (arXiv:2504.05299): PixelShuffle 4x visual token compression
  - Custom pure-PyTorch LoRALinear (no PEFT black box)
  - On Epistemic Uncertainty of Visual Tokens (NeurIPS 2025, arXiv:2510.09008):
    early vision-encoder perturbation drift for visual epistemic uncertainty
  - From Knowing to Abstaining / Rep2Act (arXiv:2609.32653):
    intermediate multimodal hidden-state extraction for latent answerability probing
  - Visual Contrastive Decoding / VCD (CVPR 2024, arXiv:2311.16922):
    clean vs. visually-noised logit KL-divergence
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Minimal pure-PyTorch Low-Rank Adaptation wrapper over nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        """Effective merged weight for PyTorch TransformerEncoderLayer eval() fast-path compatibility."""
        return self.base.weight + (self.lora_b @ self.lora_a) * self.scaling

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scaling


class PatchVisionEncoder(nn.Module):
    """Lightweight ViT backbone exposing early-layer patch activations for epistemic probing."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        vision_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.vision_dim = vision_dim

        self.patch_embed = nn.Conv2d(3, vision_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, vision_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=vision_dim,
                    nhead=num_heads,
                    dim_feedforward=vision_dim * 2,
                    dropout=0.05,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(vision_dim)

    def forward(
        self,
        pixel_values: torch.Tensor,
        early_perturbation: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pixel_values: [B, 3, H, W]
            early_perturbation: optional [B, N, D] noise injected after block 0
                                (NeurIPS 2025 arXiv:2510.09008 epistemic token probe)
        Returns:
            final_tokens: [B, N, D]
            early_tokens: [B, N, D]
        """
        x = self.patch_embed(pixel_values)  # [B, D, G, G]
        x = x.flatten(2).transpose(1, 2) + self.pos_embed  # [B, N, D]

        x = self.blocks[0](x)
        early_tokens = x
        if early_perturbation is not None:
            x = x + early_perturbation

        for blk in self.blocks[1:]:
            x = blk(x)
        return self.norm(x), early_tokens


class PixelShuffleProjector(nn.Module):
    """
    Space-to-channel Pixel Shuffle + 2-layer GELU MLP modality projector.
    Follows nanoVLM / SmolVLM (arXiv:2504.05299): compresses N patches by scale^2 (4x for scale=2).
    """

    def __init__(self, grid_size: int, vision_dim: int, llm_dim: int, scale_factor: int = 2):
        super().__init__()
        if grid_size % scale_factor != 0:
            raise ValueError(f"grid_size ({grid_size}) must be divisible by scale_factor ({scale_factor})")
        self.grid_size = grid_size
        self.scale_factor = scale_factor
        in_dim = vision_dim * (scale_factor * scale_factor)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        # vision_tokens: [B, G*G, C] -> [B, G, G, C] -> [B, G/s, G/s, C*s*s] -> [B, N/s^2, llm_dim]
        b, n, c = vision_tokens.shape
        g = self.grid_size
        s = self.scale_factor
        x = vision_tokens.view(b, g, g, c)
        x = x.view(b, g // s, s, g // s, s, c)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, (g // s) * (g // s), c * s * s)
        return self.mlp(x)


@dataclass
class NanoVLMConfig:
    img_size: int = 64
    patch_size: int = 8
    vision_dim: int = 128
    vision_depth: int = 3
    pixel_shuffle_scale: int = 2
    vocab_size: int = 35
    max_text_len: int = 16
    llm_dim: int = 192
    llm_depth: int = 3
    llm_heads: int = 4
    num_answers: int = 6


class NanoVLM(nn.Module):
    """
    End-to-end pure-PyTorch Vision-Language Model exposing:
      - logits over answer space
      - intermediate multimodal hidden state h_mid (for Rep2Act probing)
      - visual/text token representations
    """

    def __init__(self, cfg: NanoVLMConfig):
        super().__init__()
        self.cfg = cfg
        self.vision_encoder = PatchVisionEncoder(
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
            vision_dim=cfg.vision_dim,
            depth=cfg.vision_depth,
            num_heads=4,
        )
        self.projector = PixelShuffleProjector(
            grid_size=self.vision_encoder.grid_size,
            vision_dim=cfg.vision_dim,
            llm_dim=cfg.llm_dim,
            scale_factor=cfg.pixel_shuffle_scale,
        )
        self.num_visual_tokens = (self.vision_encoder.grid_size // cfg.pixel_shuffle_scale) ** 2

        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.llm_dim, padding_idx=0)
        self.total_seq_len = self.num_visual_tokens + cfg.max_text_len
        self.pos_embed = nn.Parameter(torch.randn(1, self.total_seq_len, cfg.llm_dim) * 0.02)

        self.decoder_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=cfg.llm_dim,
                    nhead=cfg.llm_heads,
                    dim_feedforward=cfg.llm_dim * 2,
                    dropout=0.05,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.llm_depth)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.llm_dim)
        self.answer_head = nn.Linear(cfg.llm_dim, cfg.num_answers)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        # Prefix-LM style (PaliGemma): bidirectional over visual tokens, causal over text tokens
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        # Allow visual tokens to attend bidirectionally to each other
        mask[: self.num_visual_tokens, : self.num_visual_tokens] = 0.0
        return mask

    def inject_lora(self, rank: int = 8, alpha: float = 16.0) -> int:
        """Freeze ALL base model parameters and wrap decoder FFN linear layers with custom LoRALinear."""
        for p in self.parameters():
            p.requires_grad = False
        wrapped = 0
        for layer in self.decoder_layers:
            layer.linear1 = LoRALinear(layer.linear1, rank=rank, alpha=alpha)
            layer.linear2 = LoRALinear(layer.linear2, rank=rank, alpha=alpha)
            wrapped += 2
        return wrapped

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        early_perturbation: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        vis_tokens, early_vis = self.vision_encoder(pixel_values, early_perturbation=early_perturbation)
        proj_vis = self.projector(vis_tokens)  # [B, N_vis, llm_dim]
        txt_embeds = self.token_embed(input_ids)  # [B, L_txt, llm_dim]

        seq = torch.cat([proj_vis, txt_embeds], dim=1)  # [B, N_vis + L_txt, llm_dim]
        seq = seq + self.pos_embed[:, : seq.size(1), :]
        attn_mask = self._causal_mask(seq.size(1), seq.device)

        h = seq
        mid_idx = max(0, len(self.decoder_layers) // 2)
        h_mid = h
        for idx, layer in enumerate(self.decoder_layers):
            h = layer(h, src_mask=attn_mask)
            if idx == mid_idx:
                h_mid = h

        h = self.final_norm(h)
        # Pool over non-padding text tokens (or last token) for multimodal answer representation
        non_pad = (input_ids != 0).float().unsqueeze(-1)  # [B, L_txt, 1]
        txt_h = h[:, self.num_visual_tokens :, :]
        txt_mid = h_mid[:, self.num_visual_tokens :, :]
        vis_h = h[:, : self.num_visual_tokens, :].mean(dim=1)

        pooled_final = (txt_h * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)
        pooled_mid = (txt_mid * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)

        logits = self.answer_head(pooled_final)
        return {
            "logits": logits,
            "h_mid": pooled_mid,  # [B, llm_dim] for Rep2Act latent probing
            "h_final": pooled_final,
            "vis_pooled": vis_h,
            "vis_tokens": vis_tokens,
            "early_vis": early_vis,
        }


@torch.no_grad()
def extract_dual_uncertainty_signals(
    model: NanoVLM,
    pixel_values: torch.Tensor,
    input_ids: torch.Tensor,
    num_perturbations: int = 5,
    ve_noise_std: float = 0.28,
    vcd_noise_std: float = 0.45,
) -> Dict[str, torch.Tensor]:
    """
    Extract decoupled visual vs. reasoning uncertainty features in pure PyTorch:
      1. u_visual_ve: Early Vision-Encoder epistemic drift (NeurIPS 2025 arXiv:2510.09008)
      2. u_vcd_kl: Clean vs. visually-noised logit KL-divergence (VCD, CVPR 2024 arXiv:2311.16922)
      3. u_vision_ablation: Clean vs. zero-vision log-prob gap (SAFE, arXiv:2609.16646)
      4. logit_entropy & max_prob: Standard decoder uncertainty baselines
      5. h_mid: Intermediate multimodal hidden state (Rep2Act, arXiv:2609.32653)
      6. img_laplacian_var: Physical image sharpness proxy (visibility axis)
    """
    model.eval()
    clean_out = model(pixel_values, input_ids)
    clean_logits = clean_out["logits"]
    clean_probs = F.softmax(clean_logits, dim=-1)
    clean_log_probs = F.log_softmax(clean_logits, dim=-1)

    max_prob, pred_id = clean_probs.max(dim=-1)
    logit_entropy = -(clean_probs * clean_log_probs).sum(dim=-1)

    # 1. Early Vision-Encoder epistemic perturbation drift across K passes
    drifts = []
    prob_vars = []
    base_vis = clean_out["vis_tokens"]
    for _ in range(num_perturbations):
        eps = torch.randn_like(clean_out["early_vis"]) * ve_noise_std
        pert_out = model(pixel_values, input_ids, early_perturbation=eps)
        vis_drift = F.mse_loss(pert_out["vis_tokens"], base_vis, reduction="none").mean(dim=(1, 2))
        drifts.append(vis_drift)
        prob_vars.append(F.softmax(pert_out["logits"], dim=-1))

    u_visual_ve = torch.stack(drifts, dim=0).mean(dim=0)  # [B]
    stacked_probs = torch.stack(prob_vars, dim=0)  # [K, B, C]
    u_mc_prob_std = stacked_probs.std(dim=0).mean(dim=-1)  # [B]

    # 2. VCD-style clean vs. Gaussian-noised image logit KL-divergence
    noised_pixels = torch.clamp(pixel_values + torch.randn_like(pixel_values) * vcd_noise_std, -1.0, 1.0)
    noised_out = model(noised_pixels, input_ids)
    noised_log_probs = F.log_softmax(noised_out["logits"], dim=-1)
    u_vcd_kl = F.kl_div(noised_log_probs, clean_probs, reduction="none").sum(dim=-1)  # [B]

    # 3. SAFE-style vision-ablated (zero image) log-prob gap for predicted token
    zero_pixels = torch.zeros_like(pixel_values)
    ablated_out = model(zero_pixels, input_ids)
    ablated_log_probs = F.log_softmax(ablated_out["logits"], dim=-1)
    clean_top_lp = clean_log_probs.gather(1, pred_id.unsqueeze(1)).squeeze(1)
    ablated_top_lp = ablated_log_probs.gather(1, pred_id.unsqueeze(1)).squeeze(1)
    u_safe_gap = clean_top_lp - ablated_top_lp  # Low gap => language-prior override

    # 4. Physical sharpness (2D Laplacian variance over luminance)
    gray = pixel_values.mean(dim=1, keepdim=True)  # [B, 1, H, W]
    lap_kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=pixel_values.device,
        dtype=pixel_values.dtype,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(gray, lap_kernel, padding=1)
    img_sharpness = lap.var(dim=(1, 2, 3))

    return {
        "logits": clean_logits,
        "probs": clean_probs,
        "pred_id": pred_id,
        "max_prob": max_prob,
        "logit_entropy": logit_entropy,
        "u_visual_ve": u_visual_ve,
        "u_mc_prob_std": u_mc_prob_std,
        "u_vcd_kl": u_vcd_kl,
        "u_safe_gap": u_safe_gap,
        "img_sharpness": img_sharpness,
        "h_mid": clean_out["h_mid"],
    }
