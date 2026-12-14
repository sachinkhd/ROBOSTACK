"""Online RL & Reward Classifier (HIL-SERL style) for RoboStack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms.functional as TF

from .policies.base import BasePolicy


class RewardClassifier(nn.Module):
    """Vision + State binary success/reward classifier `P(success | obs) in [0, 1]`."""

    def __init__(
        self,
        state_dim: int = 7,
        camera_keys: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (128, 128),
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.camera_keys = camera_keys or ["observation.images.cam_global"]
        self.image_size = image_size
        resnet = tv_models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.vis_proj = nn.Linear(512, hidden_dim)
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward_logits(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        feats = [self.state_proj(state)]
        for k in self.camera_keys:
            if k in images:
                img = images[k]
                if img.shape[-2:] != self.image_size:
                    img = TF.resize(img, list(self.image_size), antialias=True)
                feats.append(self.vis_proj(self.backbone(img).flatten(1)))
        fused = torch.stack(feats, dim=0).mean(dim=0)
        return self.head(fused).squeeze(-1)

    def compute_loss(self, images: Dict[str, torch.Tensor], state: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(self.forward_logits(images, state), labels.float())

    @torch.inference_mode()
    def predict_reward(self, images: Dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(images, state))


@dataclass
class RLTransition:
    images: Dict[str, torch.Tensor]
    state: torch.Tensor
    action: torch.Tensor
    reward: float
    task: str = "perform task"


class OnlineRLTrainer:
    """Reward-weighted HIL-SERL style policy updater over live/replay transitions."""

    def __init__(self, policy: BasePolicy, reward_model: Optional[RewardClassifier] = None, lr: float = 1e-4) -> None:
        self.policy = policy
        self.reward_model = reward_model
        self.opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
        self.buffer: List[RLTransition] = []

    def add_transition(self, transition: RLTransition) -> None:
        self.buffer.append(transition)

    def update_step(self, batch_size: int = 8) -> float:
        if not self.buffer:
            raise ValueError("Replay buffer is empty.")
        self.policy.train()
        idxs = torch.randint(0, len(self.buffer), (min(batch_size, len(self.buffer)),)).tolist()
        items = [self.buffer[i] for i in idxs]

        cam_keys = list(items[0].images.keys())
        imgs = {k: torch.stack([it.images[k] for it in items], dim=0) for k in cam_keys}
        states = torch.stack([it.state for it in items], dim=0)
        actions = torch.stack([it.action for it in items], dim=0)
        tasks = [it.task for it in items]

        # Weight updates toward positive-reward / human-intervention transitions
        rewards = torch.tensor([it.reward for it in items], dtype=states.dtype, device=states.device)
        weight = torch.clamp(1.0 + rewards.mean(), min=0.1, max=3.0)

        loss = weight * self.policy(imgs, states, actions, tasks)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.opt.step()
        return float(loss.item())

