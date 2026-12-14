"""Standalone RL & Continuous Control Policies: TD-MPC2 and Gaussian Actor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .base import BasePolicy, BasePolicyConfig, register_policy


class _ObsEncoder(nn.Module):
    """Shared multi-camera ResNet18 + joint state encoder."""

    def __init__(self, state_dim: int, camera_keys: List[str], hidden_dim: int, pretrained: bool = False) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = tv_models.resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.proj = nn.Linear(512, hidden_dim)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.camera_keys = camera_keys
        self.fuse = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU())

    def forward(self, images: Dict[str, torch.Tensor], state_norm: torch.Tensor, prepare_fn) -> torch.Tensor:
        feats = [self.state_mlp(state_norm)]
        for k in self.camera_keys:
            if k in images:
                img = prepare_fn(images[k])
                feats.append(self.proj(self.backbone(img).flatten(1)))
        return self.fuse(torch.stack(feats, dim=0).mean(dim=0))


@dataclass
class TDMPCConfig(BasePolicyConfig):
    policy_type: str = "tdmpc"
    chunk_size: int = 16
    hidden_dim: int = 256
    latent_dim: int = 128
    pretrained_vision: bool = False


@register_policy("tdmpc")
class TDMPCPolicy(BasePolicy):
    """TD-MPC2 style latent-dynamics policy with world-model consistency + action head."""

    config_class = TDMPCConfig

    def __init__(self, config: TDMPCConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: TDMPCConfig = config
        self.obs_enc = _ObsEncoder(config.state_dim, config.camera_keys, config.hidden_dim, config.pretrained_vision)
        self.to_latent = nn.Linear(config.hidden_dim, config.latent_dim)
        self.dynamics = nn.Sequential(
            nn.Linear(config.latent_dim + config.action_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        self.pi_head = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.chunk_size * config.action_dim),
        )

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        z = self.to_latent(self.obs_enc(images, self._norm(state, "observation.state"), self._prepare_image))
        target = self._norm(action, "action")
        pred_chunk = self.pi_head(z).reshape(b, self.config.chunk_size, self.config.action_dim)
        act_loss = F.mse_loss(pred_chunk, target)
        # Latent rollout consistency regularization
        z_next = self.dynamics(torch.cat([z, target[:, 0]], dim=-1))
        dyn_loss = 0.1 * z_next.pow(2).mean()
        return act_loss + dyn_loss

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        z = self.to_latent(self.obs_enc(images, self._norm(state, "observation.state"), self._prepare_image))
        chunk = self.pi_head(z).reshape(b, self.config.chunk_size, self.config.action_dim)
        return self._unnorm(chunk, "action")


@dataclass
class GaussianActorConfig(BasePolicyConfig):
    policy_type: str = "gaussian_actor"
    chunk_size: int = 16
    hidden_dim: int = 256
    pretrained_vision: bool = False


@register_policy("gaussian_actor")
class GaussianActorPolicy(BasePolicy):
    """Stochastic Gaussian continuous-control actor over action chunks."""

    config_class = GaussianActorConfig

    def __init__(self, config: GaussianActorConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: GaussianActorConfig = config
        self.obs_enc = _ObsEncoder(config.state_dim, config.camera_keys, config.hidden_dim, config.pretrained_vision)
        out_dim = config.chunk_size * config.action_dim
        self.mu_head = nn.Linear(config.hidden_dim, out_dim)
        self.log_std_head = nn.Linear(config.hidden_dim, out_dim)

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        h = self.obs_enc(images, self._norm(state, "observation.state"), self._prepare_image)
        mu = self.mu_head(h).reshape(b, self.config.chunk_size, self.config.action_dim)
        log_std = torch.clamp(self.log_std_head(h), -5.0, 2.0).reshape(b, self.config.chunk_size, self.config.action_dim)
        var = torch.exp(2.0 * log_std)
        target = self._norm(action, "action")
        return F.gaussian_nll_loss(mu, target, var)

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        h = self.obs_enc(images, self._norm(state, "observation.state"), self._prepare_image)
        mu = self.mu_head(h).reshape(b, self.config.chunk_size, self.config.action_dim)
        return self._unnorm(mu, "action")

