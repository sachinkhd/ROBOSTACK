"""Robot hardware abstraction, YAML profile loader, and mock robot for testing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


@dataclass
class RobotConfig:
    robot_name: str = "AgileX Piper Arm"
    cameras: Dict[str, str] = field(default_factory=dict)       # cam_key -> ros2 topic
    follower_topics: List[str] = field(default_factory=list)   # observation.state topics
    leader_topics: List[str] = field(default_factory=list)     # action command topics
    joint_order: List[str] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "RobotConfig":
        """Load standard ihub_server / ROS 2 YAML robot profile (e.g. piper.yaml)."""
        data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        params = data.get("ihub_server", {}).get("ros__parameters", data)
        # Pick first robot dict under ros__parameters if nested
        if "robot_name" not in params and isinstance(params, dict):
            for v in params.values():
                if isinstance(v, dict) and ("camera_topic_list" in v or "joint_topic_list" in v):
                    params = v
                    break

        cameras: Dict[str, str] = {}
        for item in params.get("camera_topic_list", []) or []:
            if isinstance(item, str) and ":" in item:
                k, t = item.split(":", 1)
                cameras[f"observation.images.{k.strip()}"] = "/" + t.strip().lstrip("/")

        followers, leaders = [], []
        for item in params.get("joint_topic_list", []) or []:
            if isinstance(item, str) and ":" in item:
                k, t = item.split(":", 1)
                topic = "/" + t.strip().lstrip("/")
                if "follower" in k.lower():
                    followers.append(topic)
                elif "leader" in k.lower():
                    leaders.append(topic)

        joint_order: List[str] = []
        raw_order = params.get("joint_order") or {}
        if isinstance(raw_order, list):
            joint_order = [str(x) for x in raw_order]
        elif isinstance(raw_order, dict):
            jlist = params.get("joint_list") or list(raw_order.keys())
            for g in jlist:
                if g in raw_order and isinstance(raw_order[g], list):
                    joint_order.extend(str(x) for x in raw_order[g])

        return cls(
            robot_name=str(params.get("robot_name", "Robot")),
            cameras=cameras,
            follower_topics=followers,
            leader_topics=leaders,
            joint_order=joint_order,
        )


class BaseRobot(ABC):
    """Unified hardware interface for ROS 2, SDKs, or simulation."""

    def __init__(self, config: RobotConfig) -> None:
        self.config = config

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def get_observation(self) -> Tuple[Dict[str, np.ndarray], np.ndarray, Optional[np.ndarray]]:
        """Return `(images_rgb_uint8, follower_state, optional_leader_action)`."""

    @abstractmethod
    def send_action(self, action: np.ndarray) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...


class MockRobot(BaseRobot):
    """In-memory deterministic robot for offline testing of DAgger & inference loops."""

    def __init__(self, config: Optional[RobotConfig] = None, image_hw: Tuple[int, int] = (480, 640)) -> None:
        cfg = config or RobotConfig(
            robot_name="Mock Piper",
            cameras={
                "observation.images.cam_global": "/camera/color/image_raw/compressed",
                "observation.images.cam_gripper": "/camera/camera/color/image_rect_raw/compressed",
            },
            follower_topics=["/joint_states_right"],
            leader_topics=["/joint_states_left"],
            joint_order=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
        )
        super().__init__(cfg)
        self.image_hw = image_hw
        self.connected = False
        self.state = np.zeros(len(cfg.joint_order), dtype=np.float32)
        self.human_action = np.full(len(cfg.joint_order), 0.05, dtype=np.float32)
        self.sent_actions: List[np.ndarray] = []

    def connect(self) -> None:
        self.connected = True

    def get_observation(self) -> Tuple[Dict[str, np.ndarray], np.ndarray, Optional[np.ndarray]]:
        imgs = {k: np.zeros((*self.image_hw, 3), dtype=np.uint8) for k in self.config.cameras}
        return imgs, self.state.copy(), self.human_action.copy()

    def send_action(self, action: np.ndarray) -> None:
        arr = np.asarray(action, dtype=np.float32)
        self.sent_actions.append(arr)
        self.state = arr.copy()

    def disconnect(self) -> None:
        self.connected = False

