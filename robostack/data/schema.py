"""Dataset schema, codec normalization, and statistics helpers for RoboStack."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VALID_VCODEC_MAP = {
    "libx264": "h264",
    "x264": "h264",
    "h264": "h264",
    "avc1": "h264",
    "hevc": "hevc",
    "libx265": "hevc",
    "h265": "hevc",
    "libaom-av1": "libaom-av1",
    "libsvtav1": "libsvtav1",
    "av1": "libsvtav1",
}


def normalize_vcodec(codec: str | None) -> str:
    """Normalize legacy/ffmpeg codec names (e.g. 'libx264' -> 'h264') without failing."""
    if not codec:
        return "h264"
    return VALID_VCODEC_MAP.get(str(codec).strip().lower(), str(codec).strip().lower())


@dataclass
class DatasetSchema:
    """Auto-detected dataset schema from meta/info.json."""

    state_dim: int
    action_dim: int
    camera_keys: List[str]
    camera_shapes: Dict[str, Tuple[int, int]]
    fps: int
    total_episodes: int
    total_frames: int
    robot_type: str = "unknown"
    codebase_version: str = "v3.0"

    @classmethod
    def from_info(cls, info: Dict[str, Any]) -> "DatasetSchema":
        feats = info.get("features") or {}
        state_dim = int((feats.get("observation.state") or {}).get("shape", [7])[0])
        action_dim = int((feats.get("action") or {}).get("shape", [7])[0])
        camera_keys: List[str] = []
        camera_shapes: Dict[str, Tuple[int, int]] = {}
        for k, v in feats.items():
            if "images." in k or v.get("dtype") in ("video", "image"):
                camera_keys.append(k)
                s = v.get("shape") or [480, 640, 3]
                if len(s) == 3 and s[0] in (1, 3, 4) and s[2] not in (1, 3, 4):
                    camera_shapes[k] = (int(s[1]), int(s[2]))
                else:
                    camera_shapes[k] = (int(s[0]), int(s[1]))
        return cls(
            state_dim=state_dim,
            action_dim=action_dim,
            camera_keys=camera_keys,
            camera_shapes=camera_shapes,
            fps=int(info.get("fps", 30)),
            total_episodes=int(info.get("total_episodes", 0)),
            total_frames=int(info.get("total_frames", 0)),
            robot_type=str(info.get("robot_type", "unknown")),
            codebase_version=str(info.get("codebase_version", "v3.0")),
        )


def compute_vector_stats(arr: np.ndarray) -> Dict[str, List[float]]:
    """Compute mean, std, min, max, q01, q99, count for a 2D [N, D] array."""
    if arr.size == 0:
        return {}
    return {
        "min": arr.min(axis=0).astype(float).tolist(),
        "max": arr.max(axis=0).astype(float).tolist(),
        "mean": arr.mean(axis=0).astype(float).tolist(),
        "std": np.maximum(arr.std(axis=0), 1e-6).astype(float).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).astype(float).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).astype(float).tolist(),
        "count": [int(arr.shape[0])],
    }


def write_tasks_parquet(tasks_map: Dict[int, str], path: Path) -> None:
    """Write tasks.parquet compatible with both RoboStack and LeRobot v3.0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(tasks_map.items(), key=lambda kv: kv[0])
    table = pa.table({
        "task_index": pa.array([k for k, _ in items], type=pa.int64()),
        "task": pa.array([v for _, v in items], type=pa.string()),
    })
    pq.write_table(table, path)


def read_tasks_parquet(path: Path) -> Dict[int, str]:
    """Read tasks.parquet regardless of whether task text is a column or pandas index."""
    if not path.exists():
        return {0: "perform task"}
    tbl = pq.read_table(path)
    cols = tbl.column_names
    if "task_index" in cols and "task" in cols:
        d = tbl.to_pydict()
        return {int(idx): str(t) for idx, t in zip(d["task_index"], d["task"])}
    df = tbl.to_pandas()
    if "task_index" in df.columns:
        return {int(row["task_index"]): str(idx) for idx, row in df.iterrows()}
    return {0: "perform task"}


def load_info_json(dataset_dir: Path) -> Dict[str, Any]:
    return json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))


def save_info_json(dataset_dir: Path, info: Dict[str, Any]) -> None:
    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

