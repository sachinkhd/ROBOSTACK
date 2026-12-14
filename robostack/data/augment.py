"""Image Augmentations (ProcessorStep) & LeRobot v2.1 -> v3.0 Dataset Converter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T

from ..processor.pipeline import ProcessorStep, register_step
from .recorder import DatasetWriter
from .schema import DatasetSchema, load_info_json


@register_step("augment_image")
class ImageAugmenterStep(ProcessorStep):
    """Applies ColorJitter and RandomAffine augmentations to camera images during training."""

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        degrees: float = 5.0,
        translate: Tuple[float, float] = (0.04, 0.04),
    ) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.degrees = degrees
        self.translate = tuple(translate)
        self._tf = T.Compose([
            T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation),
            T.RandomAffine(degrees=degrees, translate=self.translate),
        ])

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        if "images" in out and isinstance(out["images"], dict):
            out["images"] = {k: torch.clamp(self._tf(v), 0.0, 1.0) for k, v in out["images"].items()}
        for k, v in list(out.items()):
            if k.startswith("observation.images.") and isinstance(v, torch.Tensor):
                out[k] = torch.clamp(self._tf(v), 0.0, 1.0)
        return out

    def get_config(self) -> Dict[str, Any]:
        return {
            "brightness": self.brightness,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "degrees": self.degrees,
            "translate": list(self.translate),
        }


def convert_v21_to_v30(v21_dir: str | Path, output_dir: str | Path) -> Path:
    """Convert a LeRobot v2.1 dataset (episodes.jsonl + per-episode files) to RoboStack v3.0."""
    src = Path(v21_dir)
    info = load_info_json(src)
    schema = DatasetSchema.from_info(info)

    tasks_map: Dict[int, str] = {0: "perform task"}
    tasks_jsonl = src / "meta" / "tasks.jsonl"
    if tasks_jsonl.exists():
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                tasks_map[int(obj["task_index"])] = str(obj["task"])

    writer = DatasetWriter(
        root=output_dir,
        fps=schema.fps,
        state_dim=schema.state_dim,
        action_dim=schema.action_dim,
        camera_shapes=schema.camera_shapes,
        robot_type=schema.robot_type,
    )

    ep_parquets = sorted((src / "data").rglob("episode_*.parquet"))
    if not ep_parquets:
        ep_parquets = sorted((src / "data").rglob("*.parquet"))

    for pf in ep_parquets:
        tbl = pq.read_table(pf).to_pydict()
        by_ep: Dict[int, List[int]] = {}
        for i, ep in enumerate(tbl["episode_index"]):
            by_ep.setdefault(int(ep), []).append(i)

        for ep, idxs in sorted(by_ep.items()):
            # Decode per-episode video if present
            cam_frames: Dict[str, List[np.ndarray]] = {}
            for cam, (h, w) in schema.camera_shapes.items():
                candidates = list((src / "videos").rglob(f"*{cam}*/episode_{ep:06d}.mp4"))
                if not candidates:
                    candidates = list((src / "videos").rglob(f"*{ep:06d}*.mp4"))
                frames: List[np.ndarray] = []
                if candidates:
                    with av.open(str(candidates[0])) as c:
                        for fr in c.decode(video=0):
                            frames.append(fr.to_ndarray(format="rgb24"))
                while len(frames) < len(idxs):
                    frames.append(np.zeros((h, w, 3), dtype=np.uint8))
                cam_frames[cam] = frames

            task_idx = int(tbl.get("task_index", [0] * len(tbl["episode_index"]))[idxs[0]])
            task_str = tasks_map.get(task_idx, "perform task")
            for local_i, row_i in enumerate(idxs):
                imgs = {cam: cam_frames[cam][local_i] for cam in schema.camera_shapes}
                writer.add_frame(
                    state=tbl["observation.state"][row_i],
                    action=tbl["action"][row_i],
                    images=imgs,
                    timestamp=float(tbl["timestamp"][row_i]),
                )
            writer.save_episode(task=task_str)

    return writer.finalize()

