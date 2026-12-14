"""Unified standalone inference runner for all RoboStack policies."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

import torch

from .policies import load_policy
from .safety.guardrails import SafetyConfig, SafetyShield


class PolicyRunner:
    """Loads any saved RoboStack checkpoint (ACT, Diffusion, VLMAction) and runs safe control."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        safety: Optional[SafetyConfig] = None,
    ) -> None:
        self.device = device
        self.policy = load_policy(checkpoint_dir, device=device)
        self.shield = SafetyShield(safety or SafetyConfig())
        self._queue: Deque[torch.Tensor] = deque()

    def reset(self) -> None:
        self._queue.clear()
        self.shield.reset()

    def step(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        task: str = "",
    ) -> torch.Tensor:
        if not self._queue:
            imgs_b = {
                k: (v.unsqueeze(0) if v.ndim == 3 else v).to(self.device)
                for k, v in images.items()
            }
            state_b = (state.unsqueeze(0) if state.ndim == 1 else state).to(self.device)
            chunk = self.policy.select_action_chunk(imgs_b, state_b, [task])[0]
            for i in range(chunk.shape[0]):
                self._queue.append(chunk[i].cpu())

        raw_action = self._queue.popleft()
        return self.shield.apply(raw_action, current_state=state.cpu())


VLMActionRunner = PolicyRunner
