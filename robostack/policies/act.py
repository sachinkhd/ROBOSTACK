"""Fresh, standalone ACT (Action Chunking with Transformers) Policy for RoboStack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .base import BasePolicy, BasePolicyConfig, register_policy


@dataclass
class ACTConfig(BasePolicyConfig):
    policy_type: str = "act"
    chunk_size: int = 100
    hidden_dim: int = 256
    num_heads: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    latent_dim: int = 32
    kl_weight: float = 10.0
    use_vae: bool = True
    pretrained_vision: bool = False


@register_policy("act")
class ACTPolicy(BasePolicy):
    """Action Chunking with Transformers (CVAE + Multi-Camera ResNet + Transformer).

    Supports any number of cameras and mixed resolutions natively via `_prepare_image`.
    """

    config_class = ACTConfig

    def __init__(self, config: ACTConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: ACTConfig = config

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
        resnet = tv_models.resnet18(weights=weights)
        self.vision_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.vision_proj = nn.Conv2d(512, config.hidden_dim, kernel_size=1)

        self.state_proj = nn.Linear(config.state_dim, config.hidden_dim)
        self.latent_proj = nn.Linear(config.latent_dim, config.hidden_dim)

        # CVAE posterior encoder (only used during training when use_vae=True)
        if config.use_vae:
            self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_dim) * 0.02)
            self.vae_state_proj = nn.Linear(config.state_dim, config.hidden_dim)
            self.vae_action_proj = nn.Linear(config.action_dim, config.hidden_dim)
            vae_layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_dim,
                nhead=config.num_heads,
                dim_feedforward=config.hidden_dim * 4,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
            )
            self.vae_encoder = nn.TransformerEncoder(vae_layer, num_layers=2)
            self.latent_head = nn.Linear(config.hidden_dim, config.latent_dim * 2)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.num_encoder_layers)

        self.action_queries = nn.Parameter(torch.randn(1, config.chunk_size, config.hidden_dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=config.num_decoder_layers)
        self.action_head = nn.Linear(config.hidden_dim, config.action_dim)

    def _encode_observations(self, images: Dict[str, torch.Tensor], state: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        tokens = [
            self.latent_proj(z).unsqueeze(1),
            self.state_proj(self._norm(state, "observation.state")).unsqueeze(1),
        ]
        for cam in self.config.camera_keys:
            if cam not in images:
                continue
            img = self._prepare_image(images[cam])
            feat = self.vision_proj(self.vision_backbone(img))
            tokens.append(feat.flatten(2).transpose(1, 2))
        return self.encoder(torch.cat(tokens, dim=1))

    def _decode_actions(self, memory: torch.Tensor) -> torch.Tensor:
        b = memory.shape[0]
        queries = self.action_queries.expand(b, -1, -1)
        out = self.decoder(queries, memory)
        return self.action_head(out)

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        target = self._norm(action, "action")
        kl_loss = torch.tensor(0.0, device=state.device, dtype=state.dtype)

        if self.config.use_vae:
            cls_tok = self.cls_token.expand(b, -1, -1)
            st_tok = self.vae_state_proj(self._norm(state, "observation.state")).unsqueeze(1)
            ac_tok = self.vae_action_proj(target)
            vae_out = self.vae_encoder(torch.cat([cls_tok, st_tok, ac_tok], dim=1))[:, 0]
            mu, logvar = self.latent_head(vae_out).chunk(2, dim=-1)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        else:
            z = torch.zeros((b, self.config.latent_dim), device=state.device, dtype=state.dtype)

        memory = self._encode_observations(images, state, z)
        pred = self._decode_actions(memory)
        l1_loss = F.l1_loss(pred, target)
        return l1_loss + self.config.kl_weight * kl_loss

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        b = state.shape[0]
        z = torch.zeros((b, self.config.latent_dim), device=state.device, dtype=state.dtype)
        memory = self._encode_observations(images, state, z)
        pred = self._decode_actions(memory)
        return self._unnorm(pred, "action")

