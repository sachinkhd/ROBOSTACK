"""Offline Trajectory & Simulation (Gymnasium/MuJoCo) Evaluation for RoboStack."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .data.dataset import RoboDataset
from .infer import PolicyRunner
from .policies import load_policy
from .safety.guardrails import SafetyConfig


@torch.inference_mode()
def evaluate_checkpoint(
    checkpoint_dir: str | Path,
    dataset_root: str | Path,
    max_samples: int = 32,
    episodes: Optional[List[int]] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Evaluate a saved RoboStack checkpoint on offline dataset trajectories."""
    policy = load_policy(checkpoint_dir, device=device)
    cfg = policy.config
    ds = RoboDataset(
        root=dataset_root,
        chunk_size=cfg.chunk_size,
        image_size=cfg.image_size,
        max_episodes=1 if episodes is None else None,
        episodes=episodes,
    )

    n = min(max_samples, len(ds))
    if n == 0:
        raise ValueError("No samples available for evaluation.")

    sq_errs, abs_errs, smoothness_vals, latencies_ms = [], [], [], []
    for i in range(n):
        sample = ds[i]
        imgs = {k: v.unsqueeze(0).to(device) for k, v in sample["images"].items()}
        state = sample["state"].unsqueeze(0).to(device)
        gt_chunk = sample["action"].to(device)

        t0 = time.perf_counter()
        pred_chunk = policy.select_action_chunk(imgs, state, [sample["task"]])[0]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        diff = pred_chunk - gt_chunk
        sq_errs.append(diff.pow(2).cpu().numpy())
        abs_errs.append(diff.abs().cpu().numpy())
        if pred_chunk.shape[0] > 1:
            smoothness_vals.append(float((pred_chunk[1:] - pred_chunk[:-1]).abs().mean().cpu()))

    sq_arr = np.stack(sq_errs, axis=0)
    abs_arr = np.stack(abs_errs, axis=0)
    mean_lat = float(np.mean(latencies_ms))

    return {
        "checkpoint": str(checkpoint_dir),
        "policy_type": cfg.policy_type,
        "device": device,
        "samples_evaluated": n,
        "action_mse": round(float(sq_arr.mean()), 6),
        "action_mae": round(float(abs_arr.mean()), 6),
        "per_joint_mae": [round(float(x), 6) for x in abs_arr.mean(axis=(0, 1))],
        "chunk_smoothness": round(float(np.mean(smoothness_vals)) if smoothness_vals else 0.0, 6),
        "latency_ms": round(mean_lat, 2),
        "throughput_hz": round(1000.0 / max(mean_lat, 1e-6), 1),
    }


def compare_checkpoints(
    checkpoint_dirs: List[str | Path],
    dataset_root: str | Path,
    max_samples: int = 32,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> List[Dict[str, Any]]:
    """Evaluate and rank multiple checkpoints by lowest action_mse."""
    results = [
        evaluate_checkpoint(ckpt, dataset_root, max_samples=max_samples, device=device)
        for ckpt in checkpoint_dirs
    ]
    return sorted(results, key=lambda r: r["action_mse"])


class _BuiltinReachEnv:
    """Lightweight built-in kinematic sim env (`robostack/Reach7DOF-v0`) when MuJoCo isn't used."""

    def __init__(self, camera_keys: List[str], image_hw: Tuple[int, int], state_dim: int, max_steps: int = 50) -> None:
        self.camera_keys = camera_keys
        self.image_hw = image_hw
        self.state_dim = state_dim
        self.max_steps = max_steps
        self.state = np.zeros(state_dim, dtype=np.float32)
        self.target = np.full(state_dim, 0.2, dtype=np.float32)
        self.step_count = 0

    def reset(self):
        self.state = np.zeros(self.state_dim, dtype=np.float32)
        self.step_count = 0
        return self._obs(), {}

    def _obs(self) -> Dict[str, Any]:
        obs: Dict[str, Any] = {"agent_pos": self.state.copy()}
        for k in self.camera_keys:
            obs[k] = np.zeros((*self.image_hw, 3), dtype=np.uint8)
        return obs

    def step(self, action: np.ndarray):
        self.state = np.asarray(action, dtype=np.float32)[: self.state_dim]
        self.step_count += 1
        dist = float(np.linalg.norm(self.state - self.target))
        reward = -dist
        success = dist < 0.5
        terminated = False
        truncated = self.step_count >= self.max_steps
        return self._obs(), reward, terminated, truncated, {"is_success": success}

    def close(self) -> None:
        pass


def _extract_obs(obs: Any, camera_keys: List[str], state_dim: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    if isinstance(obs, dict):
        raw_state = obs.get("agent_pos", obs.get("observation.state", obs.get("state")))
        if raw_state is None:
            raw_state = np.zeros(state_dim, dtype=np.float32)
        state_t = torch.tensor(np.asarray(raw_state, dtype=np.float32).reshape(-1)[:state_dim])
        imgs: Dict[str, torch.Tensor] = {}
        pixels = obs.get("pixels")
        for idx, k in enumerate(camera_keys):
            arr = obs.get(k)
            if arr is None and isinstance(pixels, dict) and pixels:
                arr = list(pixels.values())[min(idx, len(pixels) - 1)]
            elif arr is None and isinstance(pixels, np.ndarray):
                arr = pixels
            if arr is not None:
                t = torch.from_numpy(np.asarray(arr)).float()
                if t.ndim == 3 and t.shape[-1] in (1, 3, 4):
                    t = t.permute(2, 0, 1)
                if t.max() > 1.0:
                    t = t / 255.0
                imgs[k] = t
        return imgs, state_t
    state_t = torch.tensor(np.asarray(obs, dtype=np.float32).reshape(-1)[:state_dim])
    return {}, state_t


def evaluate_sim(
    checkpoint_dir: str | Path,
    env_id: str = "robostack/Reach7DOF-v0",
    n_episodes: int = 5,
    max_steps: int = 50,
    task: str = "perform task",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Run closed-loop simulation evaluation in Gymnasium/MuJoCo or built-in Reach7DOF."""
    runner = PolicyRunner(checkpoint_dir, device=device, safety=SafetyConfig(max_step_delta=0.25))
    cfg = runner.policy.config

    if env_id == "robostack/Reach7DOF-v0":
        env = _BuiltinReachEnv(cfg.camera_keys, cfg.image_size, cfg.state_dim, max_steps=max_steps)
    else:
        import gymnasium as gym

        env = gym.make(env_id)

    rewards, lengths, successes, latencies_ms = [], [], [], []
    try:
        for _ in range(n_episodes):
            runner.reset()
            obs, _ = env.reset()
            ep_rew, ep_len, ep_ok = 0.0, 0, False
            for _ in range(max_steps):
                imgs, state_t = _extract_obs(obs, cfg.camera_keys, cfg.state_dim)
                t0 = time.perf_counter()
                act = runner.step(imgs, state_t, task=task).numpy()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, rew, term, trunc, info = env.step(act)
                ep_rew += float(rew)
                ep_len += 1
                if isinstance(info, dict) and info.get("is_success"):
                    ep_ok = True
                if term or trunc:
                    break
            rewards.append(ep_rew)
            lengths.append(ep_len)
            successes.append(1.0 if ep_ok else 0.0)
    finally:
        env.close()

    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "checkpoint": str(checkpoint_dir),
        "env_id": env_id,
        "episodes": n_episodes,
        "success_rate": round(float(np.mean(successes)), 4),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_length": round(float(np.mean(lengths)), 1),
        "latency_ms": round(mean_lat, 2),
        "throughput_hz": round(1000.0 / max(mean_lat, 1e-6), 1) if mean_lat > 0 else 0.0,
    }
