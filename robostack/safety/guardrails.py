"""Production safety guardrails for robot action execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch


@dataclass
class SafetyConfig:
    """Configurable safety bounds for joint position / velocity / smoothing."""

    joint_min: Optional[list[float]] = None
    joint_max: Optional[list[float]] = None
    max_step_delta: Optional[float] = 0.15  # max change per control step (rad)
    ema_alpha: float = 0.35                 # action smoothing (1.0 = no smoothing)


class SafetyShield:
    """Applies joint limits, per-step delta clamping, and EMA smoothing."""

    def __init__(self, config: SafetyConfig) -> None:
        self.config = config
        self._prev_action: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self._prev_action = None

    def apply(self, action: torch.Tensor, current_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = action.detach().clone().float()

        # 1. EMA smoothing
        if self._prev_action is not None and 0.0 < self.config.ema_alpha < 1.0:
            a = self.config.ema_alpha
            out = a * out + (1.0 - a) * self._prev_action

        # 2. Velocity / per-step delta clamping relative to current state (or previous action)
        ref = current_state.detach().float() if current_state is not None else self._prev_action
        if ref is not None and self.config.max_step_delta is not None and self.config.max_step_delta > 0:
            delta = torch.clamp(out - ref, -self.config.max_step_delta, self.config.max_step_delta)
            out = ref + delta

        # 3. Hard joint limits
        if self.config.joint_min is not None:
            jmin = torch.tensor(self.config.joint_min, dtype=out.dtype, device=out.device)
            out = torch.maximum(out, jmin)
        if self.config.joint_max is not None:
            jmax = torch.tensor(self.config.joint_max, dtype=out.dtype, device=out.device)
            out = torch.minimum(out, jmax)

        self._prev_action = out.clone()
        return out

