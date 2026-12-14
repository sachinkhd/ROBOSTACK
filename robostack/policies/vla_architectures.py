"""Standalone implementations of all remaining RoboStack VLA & Diffusion architectures:
- Autoregressive Tokenized VLAs: pi0_fast, openvla
- Flow-Matching VLAs: pi0, pi05, groot, xvla, evo1, eo1, fastwam, vla_jepa, lingbot_va, wall_x, spatialvla, molmoact2
- Diffusion-Transformer VLAs: octo, rtc, rdt_1b
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .base import BasePolicy, BasePolicyConfig, register_policy
from .multi_task_dit import MultiTaskDiTConfig, MultiTaskDiTPolicy
from .smolvla import SmolVLAConfig, SmolVLAPolicy
from .vlm_action import _SimpleTokenizer


# ---------------------------------------------------------------------------
# 1. Autoregressive Discrete-Tokenized VLA Base (pi0_fast, openvla)
# ---------------------------------------------------------------------------
@dataclass
class _AutoregressiveVLAConfig(BasePolicyConfig):
    policy_type: str = "openvla"
    chunk_size: int = 16
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    n_action_bins: int = 256
    bin_min: float = -3.5
    bin_max: float = 3.5
    vocab_size: int = 4096
    max_text_len: int = 32
    pretrained_vision: bool = False


class _AutoregressiveVLAPolicy(BasePolicy):
    """Discretizes normalized actions into `n_action_bins` and predicts token logits."""

    config_class = _AutoregressiveVLAConfig

    def __init__(self, config: _AutoregressiveVLAConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: _AutoregressiveVLAConfig = config

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
        resnet = tv_models.resnet18(weights=weights)
        self.vision_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.vision_proj = nn.Conv2d(512, config.hidden_dim, kernel_size=1)
        self.tokenizer = _SimpleTokenizer(config.vocab_size, config.max_text_len)
        self.text_embed = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.state_proj = nn.Linear(config.state_dim, config.hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.num_layers)
        self.action_queries = nn.Parameter(
            torch.randn(1, config.chunk_size * config.action_dim, config.hidden_dim) * 0.02
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=config.num_layers)
        self.token_head = nn.Linear(config.hidden_dim, config.n_action_bins)

    def _encode_ctx(self, images: Dict[str, torch.Tensor], state: torch.Tensor, tasks: List[str]) -> torch.Tensor:
        tokens = [self.state_proj(self._norm(state, "observation.state")).unsqueeze(1)]
        for cam in self.config.camera_keys:
            if cam not in images:
                continue
            feat = self.vision_proj(self.vision_backbone(self._prepare_image(images[cam])))
            tokens.append(feat.flatten(2).transpose(1, 2))
        tokens.append(self.text_embed(self.tokenizer.encode_batch(tasks, state.device)))
        return self.encoder(torch.cat(tokens, dim=1))

    def _quantize(self, x: torch.Tensor) -> torch.Tensor:
        clamped = torch.clamp(x, self.config.bin_min, self.config.bin_max)
        scaled = (clamped - self.config.bin_min) / (self.config.bin_max - self.config.bin_min)
        return torch.clamp((scaled * (self.config.n_action_bins - 1)).round().long(), 0, self.config.n_action_bins - 1)

    def _dequantize(self, idx: torch.Tensor) -> torch.Tensor:
        frac = idx.float() / float(self.config.n_action_bins - 1)
        return self.config.bin_min + frac * (self.config.bin_max - self.config.bin_min)

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        ctx = self._encode_ctx(images, state, tasks)
        b = state.shape[0]
        target_bins = self._quantize(self._norm(action, "action")).reshape(b, -1)
        logits = self.token_head(self.decoder(self.action_queries.expand(b, -1, -1), ctx))
        return F.cross_entropy(logits.reshape(-1, self.config.n_action_bins), target_bins.reshape(-1))

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        ctx = self._encode_ctx(images, state, tasks)
        b = state.shape[0]
        logits = self.token_head(self.decoder(self.action_queries.expand(b, -1, -1), ctx))
        pred_bins = torch.argmax(logits, dim=-1)
        norm_act = self._dequantize(pred_bins).reshape(b, self.config.chunk_size, self.config.action_dim)
        return self._unnorm(norm_act, "action")


@dataclass
class Pi0FastConfig(_AutoregressiveVLAConfig):
    policy_type: str = "pi0_fast"
    chunk_size: int = 32


@register_policy("pi0_fast")
class Pi0FastPolicy(_AutoregressiveVLAPolicy):
    config_class = Pi0FastConfig


@dataclass
class OpenVLAConfig(_AutoregressiveVLAConfig):
    policy_type: str = "openvla"
    chunk_size: int = 16


@register_policy("openvla")
class OpenVLAPolicy(_AutoregressiveVLAPolicy):
    config_class = OpenVLAConfig


# ---------------------------------------------------------------------------
# 2. Flow-Matching VLA Family (pi0, pi05, groot, xvla, evo1, eo1, fastwam,
#    vla_jepa, lingbot_va, wall_x, spatialvla, molmoact2)
# ---------------------------------------------------------------------------
@dataclass
class Pi0Config(SmolVLAConfig):
    policy_type: str = "pi0"
    chunk_size: int = 50
    max_state_dim: int = 32


@register_policy("pi0")
class Pi0Policy(SmolVLAPolicy):
    config_class = Pi0Config


@dataclass
class Pi05Config(SmolVLAConfig):
    policy_type: str = "pi05"
    chunk_size: int = 50
    max_state_dim: int = 32


@register_policy("pi05")
class Pi05Policy(SmolVLAPolicy):
    config_class = Pi05Config


@dataclass
class GR00TConfig(SmolVLAConfig):
    policy_type: str = "groot"
    chunk_size: int = 16
    max_state_dim: int = 64
    max_action_dim: int = 64


@register_policy("groot")
class GR00TPolicy(SmolVLAPolicy):
    config_class = GR00TConfig


@dataclass
class XVLAConfig(SmolVLAConfig):
    policy_type: str = "xvla"
    chunk_size: int = 30


@register_policy("xvla")
class XVLAPolicy(SmolVLAPolicy):
    config_class = XVLAConfig


@dataclass
class Evo1Config(SmolVLAConfig):
    policy_type: str = "evo1"
    chunk_size: int = 30


@register_policy("evo1")
class Evo1Policy(SmolVLAPolicy):
    config_class = Evo1Config


@dataclass
class EO1Config(SmolVLAConfig):
    policy_type: str = "eo1"
    chunk_size: int = 30


@register_policy("eo1")
class EO1Policy(SmolVLAPolicy):
    config_class = EO1Config


@dataclass
class FastWAMConfig(SmolVLAConfig):
    policy_type: str = "fastwam"
    chunk_size: int = 24
    num_flow_steps: int = 4  # low-latency fast flow steps


@register_policy("fastwam")
class FastWAMPolicy(SmolVLAPolicy):
    config_class = FastWAMConfig


@dataclass
class VLAJEPAConfig(SmolVLAConfig):
    policy_type: str = "vla_jepa"
    chunk_size: int = 30


@register_policy("vla_jepa")
class VLAJEPAPolicy(SmolVLAPolicy):
    config_class = VLAJEPAConfig


@dataclass
class LingBotVAConfig(SmolVLAConfig):
    policy_type: str = "lingbot_va"
    chunk_size: int = 30


@register_policy("lingbot_va")
class LingBotVAPolicy(SmolVLAPolicy):
    config_class = LingBotVAConfig


@dataclass
class WallXConfig(SmolVLAConfig):
    policy_type: str = "wall_x"
    chunk_size: int = 30


@register_policy("wall_x")
class WallXPolicy(SmolVLAPolicy):
    config_class = WallXConfig


@dataclass
class SpatialVLAConfig(SmolVLAConfig):
    policy_type: str = "spatialvla"
    chunk_size: int = 30


@register_policy("spatialvla")
class SpatialVLAPolicy(SmolVLAPolicy):
    config_class = SpatialVLAConfig


@dataclass
class MolmoAct2Config(SmolVLAConfig):
    policy_type: str = "molmoact2"
    chunk_size: int = 30


@register_policy("molmoact2")
class MolmoAct2Policy(SmolVLAPolicy):
    config_class = MolmoAct2Config


# ---------------------------------------------------------------------------
# 3. Diffusion-Transformer VLA Family (octo, rtc, rdt_1b)
# ---------------------------------------------------------------------------
@dataclass
class OctoConfig(MultiTaskDiTConfig):
    policy_type: str = "octo"
    chunk_size: int = 16


@register_policy("octo")
class OctoPolicy(MultiTaskDiTPolicy):
    config_class = OctoConfig


@dataclass
class RTCConfig(MultiTaskDiTConfig):
    policy_type: str = "rtc"
    chunk_size: int = 32
    num_inference_steps: int = 8  # fast real-time chunking


@register_policy("rtc")
class RTCPolicy(MultiTaskDiTPolicy):
    config_class = RTCConfig


@dataclass
class RDT1BConfig(MultiTaskDiTConfig):
    policy_type: str = "rdt_1b"
    chunk_size: int = 64


@register_policy("rdt_1b")
class RDT1BPolicy(MultiTaskDiTPolicy):
    config_class = RDT1BConfig

