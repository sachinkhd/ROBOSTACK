"""Complete A-to-Z Dataset Management Tools for RoboStack:
inspect, audit (Auto-QA), delete_episodes, trim_episode, merge, split.
Zero lerobot dependency; handles legacy 'libx264' codec metadata gracefully.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .recorder import DatasetWriter
from .schema import DatasetSchema, compute_vector_stats, load_info_json, normalize_vcodec, read_tasks_parquet


def _read_all_parquet_rows(dataset_dir: Path) -> Dict[str, List[Any]]:
    files = sorted((dataset_dir / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {dataset_dir / 'data'}")
    tables = [pq.read_table(f) for f in files]
    combined = pa.concat_tables(tables)
    return combined.to_pydict()


def _read_episode_video_map(dataset_dir: Path, camera_keys: List[str]) -> Dict[Tuple[str, int], Tuple[int, int, float, float]]:
    loc: Dict[Tuple[str, int], Tuple[int, int, float, float]] = {}
    ep_files = sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet"))
    for ef in ep_files:
        etbl = pq.read_table(ef).to_pydict()
        n = len(etbl["episode_index"])
        for r in range(n):
            ep = int(etbl["episode_index"][r])
            for cam in camera_keys:
                c_k = f"videos/{cam}/chunk_index"
                f_k = f"videos/{cam}/file_index"
                t0_k = f"videos/{cam}/from_timestamp"
                t1_k = f"videos/{cam}/to_timestamp"
                if c_k in etbl and f_k in etbl:
                    loc[(cam, ep)] = (
                        int(etbl[c_k][r]),
                        int(etbl[f_k][r]),
                        float(etbl.get(t0_k, [0.0] * n)[r]),
                        float(etbl.get(t1_k, [1e9] * n)[r]),
                    )
    return loc


def _decode_episode_frames(
    dataset_dir: Path,
    cam: str,
    ep: int,
    video_loc: Dict[Tuple[str, int], Tuple[int, int, float, float]],
    timestamps: List[float],
    fallback_hw: Tuple[int, int],
) -> List[np.ndarray]:
    """Decode exact RGB frames for one episode from its MP4 chunk."""
    chunk_idx, file_idx, base_ts, _ = video_loc.get((cam, ep), (0, 0, 0.0, 1e9))
    vid_path = dataset_dir / "videos" / cam / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"
    h, w = fallback_hw
    if not vid_path.exists() or not timestamps:
        return [np.zeros((h, w, 3), dtype=np.uint8) for _ in timestamps]

    frames_out: List[np.ndarray] = []
    with av.open(str(vid_path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        start_sec = base_ts + timestamps[0]
        pts_target = int(start_sec / tb) if tb > 0 else 0
        container.seek(pts_target, stream=stream, any_frame=False, backward=True)

        decoded: List[Tuple[float, np.ndarray]] = []
        end_sec = base_ts + timestamps[-1] + 0.1
        for fr in container.decode(video=0):
            t_sec = (fr.pts * tb) if fr.pts is not None else 0.0
            if t_sec < start_sec - 0.15:
                continue
            decoded.append((t_sec, fr.to_ndarray(format="rgb24")))
            if t_sec > end_sec and len(decoded) >= len(timestamps):
                break

        if not decoded:
            return [np.zeros((h, w, 3), dtype=np.uint8) for _ in timestamps]

        # Match each timestamp to nearest decoded frame
        dec_idx = 0
        for rel_ts in timestamps:
            target = base_ts + rel_ts
            while dec_idx + 1 < len(decoded) and abs(decoded[dec_idx + 1][0] - target) <= abs(decoded[dec_idx][0] - target):
                dec_idx += 1
            frames_out.append(decoded[dec_idx][1])
    return frames_out


class DatasetTools:
    """Complete Dataset Management API for RoboStack."""

    @staticmethod
    def inspect(dataset_dir: str | Path) -> Dict[str, Any]:
        root = Path(dataset_dir)
        info = load_info_json(root)
        schema = DatasetSchema.from_info(info)
        tasks = read_tasks_parquet(root / "meta" / "tasks.parquet")
        codecs = {
            cam: normalize_vcodec((info["features"][cam].get("info") or {}).get("video.codec"))
            for cam in schema.camera_keys
        }
        size_mb = round(sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / (1024 * 1024), 2)
        return {
            "path": str(root),
            "robot_type": schema.robot_type,
            "codebase_version": schema.codebase_version,
            "fps": schema.fps,
            "total_episodes": schema.total_episodes,
            "total_frames": schema.total_frames,
            "state_dim": schema.state_dim,
            "action_dim": schema.action_dim,
            "cameras": schema.camera_shapes,
            "codecs": codecs,
            "tasks": tasks,
            "size_mb": size_mb,
        }

    @staticmethod
    def audit(
        dataset_dir: str | Path,
        spike_threshold: float = 1.0,
        static_run_frames: int = 45,
    ) -> Dict[str, Any]:
        """Auto-QA audit: checks for NaNs, missing videos, frozen frames, and action spikes."""
        root = Path(dataset_dir)
        info = load_info_json(root)
        schema = DatasetSchema.from_info(info)
        rows = _read_all_parquet_rows(root)
        video_loc = _read_episode_video_map(root, schema.camera_keys)

        ep_indices = rows["episode_index"]
        states = np.asarray(rows["observation.state"], dtype=np.float32)
        actions = np.asarray(rows["action"], dtype=np.float32)

        by_ep: Dict[int, List[int]] = {}
        for i, ep in enumerate(ep_indices):
            by_ep.setdefault(int(ep), []).append(i)

        issues: List[Dict[str, Any]] = []
        bad_episodes: List[int] = []

        for ep, idxs in sorted(by_ep.items()):
            ep_issues: List[str] = []
            st = states[idxs]
            ac = actions[idxs]

            if not np.isfinite(st).all() or not np.isfinite(ac).all():
                ep_issues.append("NaN/Inf detected in state or action")

            if len(ac) > 1:
                deltas = np.abs(np.diff(ac, axis=0))
                max_delta = float(deltas.max())
                if max_delta > spike_threshold:
                    ep_issues.append(f"Action spike detected (max delta={max_delta:.3f} > {spike_threshold})")

                # Check longest consecutive static run
                still = (deltas.max(axis=1) < 1e-4)
                run, max_run = 0, 0
                for s in still:
                    run = run + 1 if s else 0
                    max_run = max(max_run, run)
                if max_run >= static_run_frames:
                    ep_issues.append(f"Static/frozen segment ({max_run} consecutive idle frames)")

            for cam in schema.camera_keys:
                c_idx, f_idx, _, _ = video_loc.get((cam, ep), (0, 0, 0.0, 0.0))
                vp = root / "videos" / cam / f"chunk-{c_idx:03d}" / f"file-{f_idx:03d}.mp4"
                if not vp.exists():
                    ep_issues.append(f"Missing video for {cam}: {vp.name}")

            if ep_issues:
                bad_episodes.append(ep)
                issues.append({"episode_index": ep, "frames": len(idxs), "issues": ep_issues})

        return {
            "ok": len(bad_episodes) == 0,
            "total_episodes": len(by_ep),
            "bad_episodes": bad_episodes,
            "details": issues,
        }

    @staticmethod
    def _rewrite_filtered(
        src_dirs_and_eps: List[Tuple[Path, Optional[Dict[int, Tuple[int, Optional[int]]]]]],
        output_dir: str | Path,
        drop_cameras: Optional[set[str]] = None,
        task_override_by_ep: Optional[Dict[int, str]] = None,
    ) -> Path:
        """Core engine for delete_episodes, trim_episode, merge, split, modify_tasks, and remove_feature."""
        out = Path(output_dir)
        drop_cameras = drop_cameras or set()
        first_info = load_info_json(src_dirs_and_eps[0][0])
        first_schema = DatasetSchema.from_info(first_info)
        kept_cam_shapes = {k: v for k, v in first_schema.camera_shapes.items() if k not in drop_cameras}

        writer = DatasetWriter(
            root=out,
            fps=first_schema.fps,
            state_dim=first_schema.state_dim,
            action_dim=first_schema.action_dim,
            camera_shapes=kept_cam_shapes,
            robot_type=first_schema.robot_type,
        )

        for src_dir, ep_slice_map in src_dirs_and_eps:
            info = load_info_json(src_dir)
            schema = DatasetSchema.from_info(info)
            if (schema.state_dim, schema.action_dim) != (first_schema.state_dim, first_schema.action_dim):
                raise ValueError(f"State/action dim mismatch in {src_dir}: {(schema.state_dim, schema.action_dim)}")
            src_kept_cams = [c for c in schema.camera_keys if c not in drop_cameras]
            if set(src_kept_cams) != set(kept_cam_shapes.keys()):
                raise ValueError(f"Camera mismatch in {src_dir}: {src_kept_cams} vs {list(kept_cam_shapes.keys())}")

            tasks = read_tasks_parquet(src_dir / "meta" / "tasks.parquet")
            rows = _read_all_parquet_rows(src_dir)
            video_loc = _read_episode_video_map(src_dir, src_kept_cams)

            by_ep: Dict[int, List[int]] = {}
            for i, ep in enumerate(rows["episode_index"]):
                by_ep.setdefault(int(ep), []).append(i)

            for ep in sorted(by_ep.keys()):
                if ep_slice_map is not None and ep not in ep_slice_map:
                    continue
                idxs = by_ep[ep]
                if ep_slice_map is not None:
                    start_f, end_f = ep_slice_map[ep]
                    idxs = idxs[start_f:end_f]
                if not idxs:
                    continue

                ep_ts = [float(rows["timestamp"][i]) for i in idxs]
                cam_frames: Dict[str, List[np.ndarray]] = {}
                for cam in src_kept_cams:
                    cam_frames[cam] = _decode_episode_frames(
                        src_dir, cam, ep, video_loc, ep_ts, schema.camera_shapes[cam]
                    )

                task_str = (
                    task_override_by_ep[ep]
                    if task_override_by_ep and ep in task_override_by_ep
                    else tasks.get(int(rows["task_index"][idxs[0]]), "perform task")
                )
                base_ts = ep_ts[0]
                for local_i, row_i in enumerate(idxs):
                    imgs = {cam: cam_frames[cam][local_i] for cam in src_kept_cams}
                    writer.add_frame(
                        state=rows["observation.state"][row_i],
                        action=rows["action"][row_i],
                        images=imgs,
                        timestamp=ep_ts[local_i] - base_ts,
                    )
                writer.save_episode(task=task_str)

        return writer.finalize()

    @classmethod
    def delete_episodes(
        cls,
        dataset_dir: str | Path,
        episodes_to_delete: Iterable[int],
        output_dir: str | Path,
    ) -> Path:
        root = Path(dataset_dir)
        rows = _read_all_parquet_rows(root)
        del_set = {int(e) for e in episodes_to_delete}
        all_eps = sorted({int(e) for e in rows["episode_index"]})
        keep_map = {ep: (0, None) for ep in all_eps if ep not in del_set}
        if not keep_map:
            raise ValueError("Cannot delete all episodes from a dataset.")
        return cls._rewrite_filtered([(root, keep_map)], output_dir)

    @classmethod
    def trim_episode(
        cls,
        dataset_dir: str | Path,
        episode_index: int,
        start_frame: int,
        end_frame: Optional[int],
        output_dir: str | Path,
    ) -> Path:
        root = Path(dataset_dir)
        rows = _read_all_parquet_rows(root)
        all_eps = sorted({int(e) for e in rows["episode_index"]})
        if episode_index not in all_eps:
            raise ValueError(f"Episode {episode_index} not found.")
        ep_map: Dict[int, Tuple[int, Optional[int]]] = {
            ep: (start_frame, end_frame) if ep == episode_index else (0, None)
            for ep in all_eps
        }
        return cls._rewrite_filtered([(root, ep_map)], output_dir)

    @classmethod
    def merge(cls, dataset_dirs: List[str | Path], output_dir: str | Path) -> Path:
        if len(dataset_dirs) < 2:
            raise ValueError("Provide at least 2 datasets to merge.")
        return cls._rewrite_filtered([(Path(d), None) for d in dataset_dirs], output_dir)

    @classmethod
    def split(
        cls,
        dataset_dir: str | Path,
        val_ratio: float,
        output_dir: str | Path,
    ) -> Tuple[Path, Path]:
        if not (0.0 < val_ratio < 1.0):
            raise ValueError("val_ratio must be between 0 and 1.")
        root = Path(dataset_dir)
        rows = _read_all_parquet_rows(root)
        all_eps = sorted({int(e) for e in rows["episode_index"]})
        n_val = max(1, int(round(len(all_eps) * val_ratio)))
        val_eps = set(all_eps[-n_val:])
        train_map = {ep: (0, None) for ep in all_eps if ep not in val_eps}
        val_map = {ep: (0, None) for ep in all_eps if ep in val_eps}
        out = Path(output_dir)
        train_dir = cls._rewrite_filtered([(root, train_map)], out / "train")
        val_dir = cls._rewrite_filtered([(root, val_map)], out / "val")
        return train_dir, val_dir

    @classmethod
    def modify_tasks(
        cls,
        dataset_dir: str | Path,
        episode_tasks: Dict[int, str],
        output_dir: str | Path,
    ) -> Path:
        """Update task instruction text for specified episodes."""
        return cls._rewrite_filtered([(Path(dataset_dir), None)], output_dir, task_override_by_ep=episode_tasks)

    @classmethod
    def remove_cameras(
        cls,
        dataset_dir: str | Path,
        camera_keys: Iterable[str],
        output_dir: str | Path,
    ) -> Path:
        """Drop one or more camera streams from a dataset."""
        return cls._rewrite_filtered([(Path(dataset_dir), None)], output_dir, drop_cameras=set(camera_keys))

    @staticmethod
    def recompute_stats(dataset_dir: str | Path) -> Path:
        """Recompute meta/stats.json from Parquet state & action columns."""
        root = Path(dataset_dir)
        rows = _read_all_parquet_rows(root)
        stats = {
            "observation.state": compute_vector_stats(np.asarray(rows["observation.state"], dtype=np.float32)),
            "action": compute_vector_stats(np.asarray(rows["action"], dtype=np.float32)),
        }
        stats_path = root / "meta" / "stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats_path

