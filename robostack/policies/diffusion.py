"""Fresh, standalone DDPM/DDIM Diffusion Policy for RoboStack."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .base import BasePolicy, BasePolicyConfig, register_policy


@dataclass
class DiffusionConfig(BasePolicyConfig):
    policy_type: str = "diffusion"
    chunk_size: int = 32
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 3
    num_train_timesteps: int = 100
    num_inference_steps: int = 16
    pretrained_vision: bool = False


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999).float()


@register_policy("diffusion")
class DiffusionPolicy(BasePolicy):
    """Conditional Diffusion Policy with Cosine schedule & fast DDIM inference.

    Handles arbitrary camera counts and mixed resolutions natively.
    """

    config_class = DiffusionConfig

    def __init__(self, config: DiffusionConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: DiffusionConfig = config

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
        resnet = tv_models.resnet18(weights=weights)
        self.vision_backbone = nn.Sequential(*list(resnet.children())[:-1])  # [B, 512, 1, 1]
        self.vision_proj = nn.Linear(512, config.hidden_dim)
        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )

        self.time_embed = nn.Sequential(
            nn.Linear(1, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.action_in = nn.Linear(config.action_dim, config.hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, config.chunk_size, config.hidden_dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.denoiser = nn.TransformerDecoder(dec_layer, num_layers=config.num_layers)
        self.action_out = nn.Linear(config.hidden_dim, config.action_dim)

        betas = _cosine_beta_schedule(config.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def _encode_cond(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        cond_tokens = [self.state_proj(self._norm(state, "observation.state")).unsqueeze(1)]
        for cam in self.config.camera_keys:
            if cam not in images:
                continue
            img = self._prepare_image(images[cam])
            feat = self.vision_backbone(img).flatten(1)
            cond_tokens.append(self.vision_proj(feat).unsqueeze(1))
        return torch.cat(cond_tokens, dim=1)

    def _predict_eps(self, noisy_action: torch.Tensor, t_norm: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t_norm.unsqueeze(-1)).unsqueeze(1)
        x = self.action_in(noisy_action) + self.pos_embed + t_emb
        return self.action_out(self.denoiser(x, cond))

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        cond = self._encode_cond(images, state)
        x0 = self._norm(action, "action")
        b = x0.shape[0]
        t_idx = torch.randint(0, self.config.num_train_timesteps, (b,), device=x0.device)
        a_bar = self.alphas_cumprod[t_idx].view(b, 1, 1)
        noise = torch.randn_like(x0)
        x_t = torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise
        pred_eps = self._predict_eps(x_t, t_idx.float() / self.config.num_train_timesteps, cond)
        return F.mse_loss(pred_eps, noise)

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        cond = self._encode_cond(images, state)
        b = state.shape[0]
        x = torch.randn((b, self.config.chunk_size, self.config.action_dim), device=state.device, dtype=state.dtype)

        # Deterministic DDIM sampling
        T = self.config.num_train_timesteps
        step_indices = torch.linspace(T - 1, 0, self.config.num_inference_steps, dtype=torch.long, device=state.device)
        for i, t in enumerate(step_indices):
            t_norm = torch.full((b,), float(t) / T, device=state.device, dtype=state.dtype)
            eps = self._predict_eps(x, t_norm, cond)
            a_t = self.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
            if i + 1 < len(step_indices):
                a_prev = self.alphas_cumprod[step_indices[i + 1]]
                x = torch.sqrt(a_prev) * x0_pred + torch.sqrt(1.0 - a_prev) * eps
            else:
                x = x0_pred
        return self._unnorm(x, "action")

