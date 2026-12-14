"""Standalone Parquet + MP4 PyTorch Dataset for RoboStack (zero lerobot dependency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

from .schema import DatasetSchema, compute_vector_stats, load_info_json, read_tasks_parquet


class RoboDataset(Dataset):
    """Loads chunked Parquet + MP4 robotics datasets without any lerobot dependency.

    Features:
    - Auto-detects state_dim, action_dim, and all camera keys from meta/info.json.
    - Handles mixed camera resolutions cleanly by resizing to `image_size=(H, W)`.
    - Returns action chunks `(chunk_size, action_dim)` + task instruction string.
    """

    def __init__(
        self,
        root: str | Path,
        chunk_size: int = 30,
        image_size: Tuple[int, int] = (256, 256),
        max_episodes: Optional[int] = None,
        episodes: Optional[List[int]] = None,
    ) -> None:
        self.root = Path(root)
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.info = load_info_json(self.root)
        self.schema = DatasetSchema.from_info(self.info)
        self.tasks = read_tasks_parquet(self.root / "meta" / "tasks.parquet")
        self.stats = self._load_stats()
        self._load_frames(max_episodes=max_episodes, episodes=set(episodes) if episodes is not None else None)

    def _load_stats(self) -> Dict[str, Dict[str, List[float]]]:
        stats_path = self.root / "meta" / "stats.json"
        if stats_path.exists():
            raw = json.loads(stats_path.read_text(encoding="utf-8"))
            out: Dict[str, Dict[str, List[float]]] = {}
            for k in ("observation.state", "action"):
                if k in raw:
                    out[k] = {
                        "mean": [float(x) for x in raw[k]["mean"]],
                        "std": [max(float(x), 1e-6) for x in raw[k]["std"]],
                    }
            if len(out) == 2:
                return out
        return {}

    def _load_frames(self, max_episodes: Optional[int], episodes: Optional[set[int]] = None) -> None:
        data_files = sorted((self.root / "data").rglob("*.parquet"))
        if not data_files:
            raise FileNotFoundError(f"No parquet files found under {self.root / 'data'}")

        states, actions, ep_ids, task_ids, timestamps = [], [], [], [], []
        for pf in data_files:
            tbl = pq.read_table(
                pf,
                columns=["observation.state", "action", "episode_index", "task_index", "timestamp"],
            ).to_pydict()
            for i in range(len(tbl["episode_index"])):
                ep = int(tbl["episode_index"][i])
                if max_episodes is not None and ep >= max_episodes:
                    continue
                if episodes is not None and ep not in episodes:
                    continue
                states.append(tbl["observation.state"][i])
                actions.append(tbl["action"][i])
                ep_ids.append(ep)
                task_ids.append(int(tbl["task_index"][i]))
                timestamps.append(float(tbl["timestamp"][i]))

        self.states = torch.tensor(states, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.float32)
        self.ep_ids = ep_ids
        self.task_ids = task_ids
        self.timestamps = timestamps

        self.ep_ends: Dict[int, int] = {}
        for idx, ep in enumerate(ep_ids):
            self.ep_ends[ep] = idx

        if not self.stats:
            self.stats = {
                "observation.state": compute_vector_stats(self.states.numpy()),
                "action": compute_vector_stats(self.actions.numpy()),
            }

        self.ep_video_loc: Dict[Tuple[str, int], Tuple[int, int, float]] = {}
        ep_files = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
        for ef in ep_files:
            etbl = pq.read_table(ef).to_pydict()
            n_rows = len(etbl["episode_index"])
            for r in range(n_rows):
                ep = int(etbl["episode_index"][r])
                if max_episodes is not None and ep >= max_episodes:
                    continue
                for cam in self.schema.camera_keys:
                    c_key = f"videos/{cam}/chunk_index"
                    f_key = f"videos/{cam}/file_index"
                    t_key = f"videos/{cam}/from_timestamp"
                    if c_key in etbl and f_key in etbl:
                        self.ep_video_loc[(cam, ep)] = (
                            int(etbl[c_key][r]),
                            int(etbl[f_key][r]),
                            float(etbl.get(t_key, [0.0] * n_rows)[r]),
                        )

    def _read_video_frame(self, cam: str, ep: int, rel_ts: float) -> torch.Tensor:
        chunk_idx, file_idx, base_ts = self.ep_video_loc.get((cam, ep), (0, 0, 0.0))
        vid_path = self.root / "videos" / cam / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"
        if not vid_path.exists():
            return torch.zeros(3, *self.image_size, dtype=torch.float32)

        target_sec = base_ts + rel_ts
        with av.open(str(vid_path)) as container:
            stream = container.streams.video[0]
            tb = float(stream.time_base)
            pts_target = int(target_sec / tb) if tb > 0 else 0
            container.seek(pts_target, stream=stream, any_frame=False, backward=True)
            chosen = None
            for frame in container.decode(video=0):
                chosen = frame
                if frame.pts is not None and frame.pts * tb >= target_sec - 0.01:
                    break
            if chosen is None:
                return torch.zeros(3, *self.image_size, dtype=torch.float32)
            arr = chosen.to_ndarray(format="rgb24")
            tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            return TF.resize(tensor, list(self.image_size), antialias=True)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep = self.ep_ids[idx]
        end_idx = self.ep_ends[ep]
        chunk_indices = [min(idx + i, end_idx) for i in range(self.chunk_size)]
        action_chunk = self.actions[chunk_indices]

        images: Dict[str, torch.Tensor] = {}
        rel_ts = self.timestamps[idx]
        for cam in self.schema.camera_keys:
            images[cam] = self._read_video_frame(cam, ep, rel_ts)

        return {
            "images": images,
            "state": self.states[idx],
            "action": action_chunk,
            "task": self.tasks.get(self.task_ids[idx], "perform task"),
        }


ParquetVideoDataset = RoboDataset
