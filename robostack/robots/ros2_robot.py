"""Native ROS 2 Robot Bridge (rclpy) with depth=1 low-latency QoS."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base import BaseRobot, RobotConfig


class ROS2Robot(BaseRobot):
    """Subscribes to ROS 2 cameras & JointState topics and publishes JointState actions."""

    def __init__(self, config: RobotConfig, node_name: str = "robostack_robot_bridge") -> None:
        super().__init__(config)
        self.node_name = node_name
        self._lock = threading.Lock()
        self._images: Dict[str, np.ndarray] = {}
        self._joints: Dict[str, np.ndarray] = {}
        self._node = None
        self._executor = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._pubs: List[object] = []

    def connect(self) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage, Image, JointState

        if not rclpy.ok():
            rclpy.init()

        self._node = Node(self.node_name)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        for cam_key, topic in self.config.cameras.items():
            if topic.endswith("/compressed"):
                self._node.create_subscription(
                    CompressedImage,
                    topic,
                    lambda msg, k=cam_key: self._on_compressed(k, msg),
                    qos,
                )
            else:
                self._node.create_subscription(
                    Image,
                    topic,
                    lambda msg, k=cam_key: self._on_raw_image(k, msg),
                    qos,
                )

        for topic in set(self.config.follower_topics + self.config.leader_topics):
            self._node.create_subscription(
                JointState,
                topic,
                lambda msg, t=topic: self._on_joint(t, msg),
                10,
            )

        self._pubs = [
            self._node.create_publisher(JointState, topic, 10)
            for topic in self.config.leader_topics
        ]

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._running = True
        self._thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._thread.start()

    def _spin_loop(self) -> None:
        while self._running and self._executor is not None:
            try:
                self._executor.spin_once(timeout_sec=0.005)
            except Exception:
                break

    def _on_compressed(self, cam_key: str, msg) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            with self._lock:
                self._images[cam_key] = rgb

    def _on_raw_image(self, cam_key: str, msg) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "bgr8":
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        with self._lock:
            self._images[cam_key] = arr.copy()

    def _on_joint(self, topic: str, msg) -> None:
        if not msg.position:
            return
        by_name = dict(zip(msg.name, msg.position))
        if self.config.joint_order and all(j in by_name for j in self.config.joint_order):
            vec = np.array([by_name[j] for j in self.config.joint_order], dtype=np.float32)
        else:
            vec = np.array(msg.position, dtype=np.float32)
        with self._lock:
            self._joints[topic] = vec

    def get_observation(self) -> Tuple[Dict[str, np.ndarray], np.ndarray, Optional[np.ndarray]]:
        with self._lock:
            imgs = {k: v.copy() for k, v in self._images.items()}
            state = (
                self._joints[self.config.follower_topics[0]].copy()
                if self.config.follower_topics and self.config.follower_topics[0] in self._joints
                else np.zeros(len(self.config.joint_order) or 7, dtype=np.float32)
            )
            leader = (
                self._joints[self.config.leader_topics[0]].copy()
                if self.config.leader_topics and self.config.leader_topics[0] in self._joints
                else None
            )
        return imgs, state, leader

    def send_action(self, action: np.ndarray) -> None:
        if not self._pubs:
            return
        from sensor_msgs.msg import JointState

        msg = JointState()
        msg.name = list(self.config.joint_order)
        msg.position = [float(x) for x in action]
        for pub in self._pubs:
            pub.publish(msg)

    def disconnect(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._executor is not None and self._node is not None:
            self._executor.remove_node(self._node)
            self._node.destroy_node()

