"""Standalone SmolVLA-architecture Policy (state padding + Flow-Matching Expert, zero lerobot)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from .base import register_policy
from .vlm_action import VLMActionConfig, VLMActionPolicy


@dataclass
class SmolVLAConfig(VLMActionConfig):
    """SmolVLA-compatible config with state padding up to `max_state_dim`."""

    policy_type: str = "smolvla"
    chunk_size: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32


@register_policy("smolvla")
class SmolVLAPolicy(VLMActionPolicy):
    """Standalone SmolVLA-style Flow-Matching policy.

    Pads state & action vectors to `max_state_dim`/`max_action_dim` so checkpoints
    never break on 6-vs-7 joint mismatches or varying camera counts.
    """

    config_class = SmolVLAConfig

    def __init__(self, config: SmolVLAConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        # Build internal projections at max_state_dim / max_action_dim, while keeping real dims in config
        super().__init__(config, stats=stats)
        self.config: SmolVLAConfig = config

    def _pad_state(self, state: torch.Tensor) -> torch.Tensor:
        s = self._norm(state, "observation.state")
        if s.shape[-1] < self.config.state_dim:
            pad = self.config.state_dim - s.shape[-1]
            s = F.pad(s, (0, pad))
        return s[..., : self.config.state_dim]

    def _encode_context(self, images: Dict[str, torch.Tensor], state: torch.Tensor, tasks: List[str]) -> torch.Tensor:
        tokens = []
        for cam_key in self.config.camera_keys:
            if cam_key not in images:
                continue
            tokens.append(self._encode_image(images[cam_key]))
        tokens.append(self._encode_text(tasks, state.device))
        tokens.append(self.state_proj(self._pad_state(state)).unsqueeze(1))
        return self.context_encoder(torch.cat(tokens, dim=1))

