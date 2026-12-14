"""Standalone VQ-BeT (Vector-Quantized Behavior Transformer) Policy for RoboStack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .base import BasePolicy, BasePolicyConfig, register_policy


@dataclass
class VQBeTConfig(BasePolicyConfig):
    policy_type: str = "vqbet"
    chunk_size: int = 16
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    codebook_size: int = 64
    commitment_weight: float = 0.25
    pretrained_vision: bool = False


class _VectorQuantizer(nn.Module):
    """Straight-through VQ codebook over flattened action chunks."""

    def __init__(self, num_codes: int, dim: int, commitment_weight: float = 0.25) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.commitment_weight = commitment_weight
        self.codebook = nn.Embedding(num_codes, dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor):
        # z: [B, D]
        dists = (
            z.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * z @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = torch.argmin(dists, dim=1)
        z_q = self.codebook(indices)
        vq_loss = F.mse_loss(z_q, z.detach()) + self.commitment_weight * F.mse_loss(z, z_q.detach())
        z_st = z + (z_q - z).detach()
        return z_st, indices, vq_loss


@register_policy("vqbet")
class VQBeTPolicy(BasePolicy):
    """Vector-Quantized Behavior Transformer with discrete codebook + continuous residual offset."""

    config_class = VQBeTConfig

    def __init__(self, config: VQBeTConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: VQBeTConfig = config

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
        resnet = tv_models.resnet18(weights=weights)
        self.vision_backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.vision_proj = nn.Linear(512, config.hidden_dim)
        self.state_proj = nn.Linear(config.state_dim, config.hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.obs_encoder = nn.TransformerEncoder(enc_layer, num_layers=config.num_layers)

        flat_act = config.chunk_size * config.action_dim
        self.action_encoder = nn.Sequential(
            nn.Linear(flat_act, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.vq = _VectorQuantizer(config.codebook_size, config.hidden_dim, config.commitment_weight)
        self.code_decoder = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, flat_act),
        )

        self.code_logits = nn.Linear(config.hidden_dim, config.codebook_size)
        self.offset_head = nn.Linear(config.hidden_dim, flat_act)

    def _encode_obs(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        tokens = [self.state_proj(self._norm(state, "observation.state")).unsqueeze(1)]
        for cam in self.config.camera_keys:
            if cam not in images:
                continue
            img = self._prepare_image(images[cam])
            tokens.append(self.vision_proj(self.vision_backbone(img).flatten(1)).unsqueeze(1))
        return self.obs_encoder(torch.cat(tokens, dim=1))[:, 0]

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        target = self._norm(action, "action").reshape(b, -1)
        z = self.action_encoder(target)
        z_q, target_idx, vq_loss = self.vq(z)
        recon_loss = F.mse_loss(self.code_decoder(z_q), target)

        obs_feat = self._encode_obs(images, state)
        logits = self.code_logits(obs_feat)
        cls_loss = F.cross_entropy(logits, target_idx)

        pred_base = self.code_decoder(self.vq.codebook(target_idx).detach())
        pred_offset = self.offset_head(obs_feat)
        offset_loss = F.l1_loss(pred_base + pred_offset, target)
        return vq_loss + recon_loss + cls_loss + offset_loss

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        obs_feat = self._encode_obs(images, state)
        best_idx = torch.argmax(self.code_logits(obs_feat), dim=-1)
        base_flat = self.code_decoder(self.vq.codebook(best_idx))
        offset_flat = self.offset_head(obs_feat)
        chunk = (base_flat + offset_flat).reshape(b, self.config.chunk_size, self.config.action_dim)
        return self._unnorm(chunk, "action")

