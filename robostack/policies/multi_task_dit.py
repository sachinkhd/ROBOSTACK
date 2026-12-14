"""Standalone Multi-Task Diffusion Transformer (DiT) Policy for RoboStack."""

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
class MultiTaskDiTConfig(BasePolicyConfig):
    policy_type: str = "multi_task_dit"
    chunk_size: int = 32
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 3
    num_train_timesteps: int = 100
    num_inference_steps: int = 16
    vocab_size: int = 4096
    max_text_len: int = 32
    pretrained_vision: bool = False


class _DiTBlock(nn.Module):
    """Transformer block with AdaLN-Zero timestep + task conditioning."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

    def forward(self, x: torch.Tensor, cond_seq: torch.Tensor, t_cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(t_cond).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1
        x = x + gate1 * self.attn(h, h, h, need_weights=False)[0]
        h2 = self.norm2(x)
        x = x + self.cross_attn(h2, cond_seq, cond_seq, need_weights=False)[0]
        h3 = self.norm3(x) * (1 + scale2) + shift2
        x = x + gate2 * self.mlp(h3)
        return x


@register_policy("multi_task_dit")
class MultiTaskDiTPolicy(BasePolicy):
    """Language-conditioned Multi-Task Diffusion Transformer (DiT)."""

    config_class = MultiTaskDiTConfig

    def __init__(self, config: MultiTaskDiTConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: MultiTaskDiTConfig = config

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
        resnet = tv_models.resnet18(weights=weights)
        self.vision_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.vision_proj = nn.Conv2d(512, config.hidden_dim, kernel_size=1)
        self.text_embed = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.state_proj = nn.Linear(config.state_dim, config.hidden_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(1, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.action_in = nn.Linear(config.action_dim, config.hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, config.chunk_size, config.hidden_dim) * 0.02)
        self.blocks = nn.ModuleList([_DiTBlock(config.hidden_dim, config.num_heads) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.action_out = nn.Linear(config.hidden_dim, config.action_dim)

        steps = config.num_train_timesteps + 1
        x = torch.linspace(0, config.num_train_timesteps, steps, dtype=torch.float64)
        ac = torch.cos(((x / config.num_train_timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        betas = torch.clamp(1 - (ac[1:] / ac[:-1]), 0.0001, 0.9999).float()
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas, dim=0))

    def _encode_cond(self, images: Dict[str, torch.Tensor], state: torch.Tensor, tasks: List[str]) -> torch.Tensor:
        tokens = [self.state_proj(self._norm(state, "observation.state")).unsqueeze(1)]
        for cam in self.config.camera_keys:
            if cam not in images:
                continue
            feat = self.vision_proj(self.vision_backbone(self._prepare_image(images[cam])))
            tokens.append(feat.flatten(2).transpose(1, 2))
        ids = torch.zeros((len(tasks), self.config.max_text_len), dtype=torch.long, device=state.device)
        for b, txt in enumerate(tasks):
            for i, tok in enumerate((txt or "").strip().lower().split()[: self.config.max_text_len]):
                ids[b, i] = (sum(ord(c) * (j + 1) for j, c in enumerate(tok)) % (self.config.vocab_size - 1)) + 1
        tokens.append(self.text_embed(ids))
        return torch.cat(tokens, dim=1)

    def _denoise(self, x: torch.Tensor, t_norm: torch.Tensor, cond_seq: torch.Tensor) -> torch.Tensor:
        t_cond = self.time_mlp(t_norm.unsqueeze(-1))
        h = self.action_in(x) + self.pos_embed
        for blk in self.blocks:
            h = blk(h, cond_seq, t_cond)
        return self.action_out(self.final_norm(h))

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        cond = self._encode_cond(images, state, tasks)
        x0 = self._norm(action, "action")
        b = x0.shape[0]
        t_idx = torch.randint(0, self.config.num_train_timesteps, (b,), device=x0.device)
        a_bar = self.alphas_cumprod[t_idx].view(b, 1, 1)
        noise = torch.randn_like(x0)
        x_t = torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise
        pred = self._denoise(x_t, t_idx.float() / self.config.num_train_timesteps, cond)
        return F.mse_loss(pred, noise)

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        cond = self._encode_cond(images, state, tasks)
        b = state.shape[0]
        x = torch.randn((b, self.config.chunk_size, self.config.action_dim), device=state.device, dtype=state.dtype)
        T = self.config.num_train_timesteps
        step_indices = torch.linspace(T - 1, 0, self.config.num_inference_steps, dtype=torch.long, device=state.device)
        for i, t in enumerate(step_indices):
            t_norm = torch.full((b,), float(t) / T, device=state.device, dtype=state.dtype)
            eps = self._denoise(x, t_norm, cond)
            a_t = self.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
            if i + 1 < len(step_indices):
                a_prev = self.alphas_cumprod[step_indices[i + 1]]
                x = torch.sqrt(a_prev) * x0_pred + torch.sqrt(1.0 - a_prev) * eps
            else:
                x = x0_pred
        return self._unnorm(x, "action")

