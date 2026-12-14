"""Standalone Parquet + MP4 dataset writer (create, append, save episodes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .schema import compute_vector_stats, save_info_json, write_tasks_parquet


class DatasetWriter:
    """Writes chunked Parquet + MP4 robotics datasets with zero lerobot dependency."""

    def __init__(
        self,
        root: str | Path,
        fps: int = 30,
        state_dim: int = 7,
        action_dim: int = 7,
        camera_shapes: Optional[Dict[str, Tuple[int, int]]] = None,
        robot_type: str = "piper",
        chunks_size: int = 1000,
    ) -> None:
        self.root = Path(root)
        self.fps = int(fps)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.camera_shapes = camera_shapes or {
            "observation.images.cam_global": (480, 640),
            "observation.images.cam_gripper": (480, 640),
        }
        self.robot_type = robot_type
        self.chunks_size = chunks_size

        (self.root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        for cam in self.camera_shapes:
            (self.root / "videos" / cam / "chunk-000").mkdir(parents=True, exist_ok=True)

        self._ep_buffer: List[Dict[str, Any]] = []
        self._all_rows: List[Dict[str, Any]] = []
        self._episode_meta: List[Dict[str, Any]] = []
        self._tasks: Dict[str, int] = {}
        self._next_episode_idx = 0
        self._global_frame_idx = 0

    def add_frame(
        self,
        state: np.ndarray | List[float],
        action: np.ndarray | List[float],
        images: Dict[str, np.ndarray],
        timestamp: Optional[float] = None,
    ) -> None:
        """Buffer one synchronized frame `(H, W, 3) uint8 RGB` for the current episode."""
        frame_idx = len(self._ep_buffer)
        ts = float(timestamp) if timestamp is not None else frame_idx / float(self.fps)
        self._ep_buffer.append({
            "state": [float(x) for x in state],
            "action": [float(x) for x in action],
            "images": {k: np.asarray(v, dtype=np.uint8) for k, v in images.items()},
            "timestamp": ts,
        })

    def discard_episode(self) -> None:
        self._ep_buffer.clear()

    def save_episode(self, task: str = "perform task") -> int:
        """Encode current episode frames to MP4 + append to dataset buffers."""
        if not self._ep_buffer:
            raise ValueError("Cannot save an empty episode.")

        ep_idx = self._next_episode_idx
        self._next_episode_idx += 1
        task_idx = self._tasks.setdefault(task, len(self._tasks))

        chunk_idx = ep_idx // self.chunks_size
        file_idx = ep_idx  # clean 1-file-per-episode or chunked writer
        n_frames = len(self._ep_buffer)
        from_idx = self._global_frame_idx
        to_idx = from_idx + n_frames

        # Encode each camera to MP4 (h264 yuv420p)
        ep_meta_row: Dict[str, Any] = {
            "episode_index": ep_idx,
            "tasks": [task],
            "length": n_frames,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": from_idx,
            "dataset_to_index": to_idx,
        }

        for cam, (h, w) in self.camera_shapes.items():
            vid_dir = self.root / "videos" / cam / f"chunk-{chunk_idx:03d}"
            vid_dir.mkdir(parents=True, exist_ok=True)
            vid_path = vid_dir / f"file-{file_idx:03d}.mp4"
            with av.open(str(vid_path), mode="w") as container:
                stream = container.add_stream("libx264", rate=self.fps)
                stream.width = w
                stream.height = h
                stream.pix_fmt = "yuv420p"
                for fr in self._ep_buffer:
                    arr = fr["images"].get(cam)
                    if arr is None:
                        arr = np.zeros((h, w, 3), dtype=np.uint8)
                    av_frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                    for pkt in stream.encode(av_frame):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)

            ep_meta_row[f"videos/{cam}/chunk_index"] = chunk_idx
            ep_meta_row[f"videos/{cam}/file_index"] = file_idx
            ep_meta_row[f"videos/{cam}/from_timestamp"] = 0.0
            ep_meta_row[f"videos/{cam}/to_timestamp"] = float(n_frames) / float(self.fps)

        for frame_i, fr in enumerate(self._ep_buffer):
            self._all_rows.append({
                "observation.state": fr["state"],
                "action": fr["action"],
                "episode_index": ep_idx,
                "frame_index": frame_i,
                "timestamp": fr["timestamp"],
                "index": self._global_frame_idx,
                "task_index": task_idx,
            })
            self._global_frame_idx += 1

        self._episode_meta.append(ep_meta_row)
        self._ep_buffer.clear()
        return ep_idx

    def finalize(self) -> Path:
        """Write consolidated Parquet data, episode metadata, tasks, stats, and info.json."""
        if not self._all_rows:
            raise ValueError("No episodes saved to finalize.")

        # 1. Data Parquet
        data_table = pa.table({
            "observation.state": pa.array([r["observation.state"] for r in self._all_rows], type=pa.list_(pa.float32())),
            "action": pa.array([r["action"] for r in self._all_rows], type=pa.list_(pa.float32())),
            "episode_index": pa.array([r["episode_index"] for r in self._all_rows], type=pa.int64()),
            "frame_index": pa.array([r["frame_index"] for r in self._all_rows], type=pa.int64()),
            "timestamp": pa.array([r["timestamp"] for r in self._all_rows], type=pa.float32()),
            "index": pa.array([r["index"] for r in self._all_rows], type=pa.int64()),
            "task_index": pa.array([r["task_index"] for r in self._all_rows], type=pa.int64()),
        })
        pq.write_table(data_table, self.root / "data" / "chunk-000" / "file-000.parquet")

        # 2. Episodes metadata Parquet
        ep_cols: Dict[str, Any] = {}
        for k in self._episode_meta[0]:
            ep_cols[k] = [row[k] for row in self._episode_meta]
        pq.write_table(pa.table(ep_cols), self.root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

        # 3. Tasks Parquet
        idx_to_task = {idx: t for t, idx in self._tasks.items()}
        write_tasks_parquet(idx_to_task, self.root / "meta" / "tasks.parquet")

        # 4. Stats JSON
        states_np = np.array([r["observation.state"] for r in self._all_rows], dtype=np.float32)
        actions_np = np.array([r["action"] for r in self._all_rows], dtype=np.float32)
        stats = {
            "observation.state": compute_vector_stats(states_np),
            "action": compute_vector_stats(actions_np),
        }
        (self.root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

        # 5. Info JSON (always stores canonical 'h264' codec)
        features: Dict[str, Any] = {
            "observation.state": {"dtype": "float32", "shape": [self.state_dim]},
            "action": {"dtype": "float32", "shape": [self.action_dim]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        }
        for cam, (h, w) in self.camera_shapes.items():
            features[cam] = {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": h,
                    "video.width": w,
                    "video.channels": 3,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                },
            }

        info = {
            "codebase_version": "v3.0",
            "robot_type": self.robot_type,
            "total_episodes": len(self._episode_meta),
            "total_frames": len(self._all_rows),
            "total_tasks": len(self._tasks),
            "chunks_size": self.chunks_size,
            "fps": self.fps,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }
        save_info_json(self.root, info)
        return self.root

