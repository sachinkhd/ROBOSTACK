"""DAgger (Human-in-the-Loop) live inference & recovery dataset collector."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .data.recorder import DatasetWriter
from .infer import PolicyRunner
from .robots.base import BaseRobot
from .safety.guardrails import SafetyConfig


class DAggerLoop:
    """Runs live policy inference with instant human takeover & recovery recording."""

    def __init__(
        self,
        robot: BaseRobot,
        checkpoint_dir: str | Path,
        recovery_dataset_dir: str | Path,
        task: str = "perform task",
        fps: int = 30,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        safety: Optional[SafetyConfig] = None,
    ) -> None:
        self.robot = robot
        self.task = task
        self.fps = fps
        self.runner = PolicyRunner(checkpoint_dir, device=device, safety=safety)
        cam_shapes = {
            k: self.runner.policy.config.image_size for k in self.runner.policy.config.camera_keys
        }
        self.writer = DatasetWriter(
            root=recovery_dataset_dir,
            fps=fps,
            state_dim=self.runner.policy.config.state_dim,
            action_dim=self.runner.policy.config.action_dim,
            camera_shapes=cam_shapes,
            robot_type=robot.config.robot_name,
        )
        self.human_override = False
        self._recorded_frames = 0
        self._saved_episodes = 0

    def set_human_override(self, active: bool) -> None:
        if active and not self.human_override:
            self.runner.reset()
        elif not active and self.human_override and self._recorded_frames > 0:
            self.save_recovery_episode()
        self.human_override = active

    def step_once(self) -> np.ndarray:
        """Execute one control tick: policy action OR human recovery recording."""
        imgs_np, state_np, leader_np = self.robot.get_observation()

        if self.human_override:
            act = leader_np if leader_np is not None else state_np
            # Resize images to writer's expected shape if needed
            import cv2

            resized = {}
            for k, (h, w) in self.writer.camera_shapes.items():
                arr = imgs_np.get(k)
                if arr is None:
                    resized[k] = np.zeros((h, w, 3), dtype=np.uint8)
                elif arr.shape[:2] != (h, w):
                    resized[k] = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
                else:
                    resized[k] = arr
            self.writer.add_frame(state=state_np, action=act, images=resized)
            self._recorded_frames += 1
            return act

        imgs_t = {
            k: torch.from_numpy(v).permute(2, 0, 1).float() / 255.0
            for k, v in imgs_np.items()
        }
        state_t = torch.from_numpy(state_np).float()
        action = self.runner.step(imgs_t, state_t, task=self.task).numpy()
        self.robot.send_action(action)
        return action

    def save_recovery_episode(self) -> Optional[int]:
        if self._recorded_frames == 0:
            return None
        ep_idx = self.writer.save_episode(task=self.task)
        self._recorded_frames = 0
        self._saved_episodes += 1
        return ep_idx

    def finalize_recovery(self) -> Optional[Path]:
        if self._recorded_frames > 0:
            self.save_recovery_episode()
        if self._saved_episodes == 0:
            return None
        return self.writer.finalize()

