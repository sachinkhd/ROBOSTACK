"""Pretrained Checkpoint Loader & Weight-Mapping Adapter (HuggingFace / LeRobot -> RoboStack).

Loads external `config.json`, `model.safetensors`, and normalizer `.safetensors`
without importing `lerobot`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .base import BasePolicy, load_policy, make_policy


def _resolve_checkpoint_dir(repo_or_dir: str | Path) -> Path:
    p = Path(repo_or_dir).expanduser()
    if p.exists():
        if (p / "pretrained_model").is_dir():
            return p / "pretrained_model"
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(repo_or_dir), repo_type="model"))


def _extract_normalizer_stats(ckpt_dir: Path) -> Dict[str, Dict[str, List[float]]]:
    """Read stats.json or external LeRobot normalizer safetensors."""
    stats_json = ckpt_dir / "stats.json"
    if stats_json.exists():
        return json.loads(stats_json.read_text(encoding="utf-8"))

    out: Dict[str, Dict[str, List[float]]] = {}
    for sf in sorted(ckpt_dir.glob("*normalizer*.safetensors")):
        tensors = load_file(str(sf), device="cpu")
        for key in ("observation.state", "action"):
            entry: Dict[str, List[float]] = {}
            for stat_name in ("mean", "std", "min", "max"):
                t_key = f"{key}.{stat_name}"
                if t_key in tensors:
                    vals = tensors[t_key].float().reshape(-1).tolist()
                    if stat_name == "std":
                        vals = [max(float(v), 1e-6) for v in vals]
                    entry[stat_name] = vals
            if entry:
                out[key] = entry
        if out:
            break
    return out


def inspect_external_checkpoint(repo_or_dir: str | Path) -> Dict[str, Any]:
    """Inspect an external or RoboStack checkpoint directory / HF repo without lerobot."""
    ckpt_dir = _resolve_checkpoint_dir(repo_or_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))

    # RoboStack native format
    if "policy_type" in cfg and "state_dim" in cfg:
        return {
            "path": str(ckpt_dir),
            "format": "robostack",
            "policy_type": cfg["policy_type"],
            "state_dim": cfg["state_dim"],
            "action_dim": cfg["action_dim"],
            "camera_keys": cfg.get("camera_keys", []),
            "image_size": tuple(cfg.get("image_size", [256, 256])),
            "chunk_size": cfg.get("chunk_size", 30),
            "stats": _extract_normalizer_stats(ckpt_dir),
        }

    # External (HuggingFace / LeRobot) config.json format
    in_feats = cfg.get("input_features") or {}
    out_feats = cfg.get("output_features") or {}
    state_dim = int((in_feats.get("observation.state") or {}).get("shape", [7])[0])
    action_dim = int((out_feats.get("action") or {}).get("shape", [7])[0])

    camera_keys: List[str] = []
    image_size = (256, 256)
    for k, v in in_feats.items():
        if v.get("type") == "VISUAL" or "images." in k:
            camera_keys.append(k)
            sh = v.get("shape") or [3, 256, 256]
            if len(sh) == 3:
                image_size = (int(sh[1]), int(sh[2])) if sh[0] in (1, 3, 4) else (int(sh[0]), int(sh[1]))

    ptype = str(cfg.get("type") or cfg.get("policy_type") or "vlm_action").lower()
    if ptype == "pi05" or "pi05" in str(ckpt_dir).lower():
        ptype = "pi05"

    weights_path = ckpt_dir / "model.safetensors"
    n_tensors = 0
    if weights_path.exists():
        with safe_open(str(weights_path), framework="pt") as f:
            n_tensors = len(f.keys())

    return {
        "path": str(ckpt_dir),
        "format": "external",
        "policy_type": ptype,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "camera_keys": camera_keys or ["observation.images.cam_global", "observation.images.cam_gripper"],
        "image_size": image_size,
        "chunk_size": int(cfg.get("chunk_size", 30)),
        "vlm_model_id": cfg.get("vlm_model_name"),
        "num_tensors": n_tensors,
        "stats": _extract_normalizer_stats(ckpt_dir),
    }


def load_external_checkpoint(
    repo_or_dir: str | Path,
    policy_type: Optional[str] = None,
    device: str = "cpu",
    stats_override: Optional[Dict[str, Any]] = None,
    state_dim_override: Optional[int] = None,
    action_dim_override: Optional[int] = None,
    camera_keys_override: Optional[List[str]] = None,
) -> Tuple[BasePolicy, Dict[str, Any]]:
    """Load a RoboStack or external (HF / LeRobot) checkpoint with shape-safe weight mapping."""
    meta = inspect_external_checkpoint(repo_or_dir)
    ckpt_dir = Path(meta["path"])

    if meta["format"] == "robostack" and policy_type is None and state_dim_override is None:
        pol = load_policy(ckpt_dir, device=device)
        return pol, {"format": "robostack", "loaded_keys": len(pol.state_dict()), "skipped_keys": 0}

    target_type = (policy_type or meta["policy_type"]).lower()
    stats = stats_override or meta.get("stats") or {}

    policy = make_policy(
        policy_type=target_type,
        stats=stats,
        state_dim=state_dim_override or meta["state_dim"],
        action_dim=action_dim_override or meta["action_dim"],
        camera_keys=camera_keys_override or meta["camera_keys"],
        image_size=meta["image_size"],
        chunk_size=meta["chunk_size"],
    )

    weights_path = ckpt_dir / "model.safetensors"
    loaded_keys, skipped_keys = [], []
    if weights_path.exists():
        ext_sd = load_file(str(weights_path), device="cpu")
        cur_sd = policy.state_dict()
        mapped_sd: Dict[str, torch.Tensor] = {}

        for ext_k, ext_v in ext_sd.items():
            candidates = [ext_k, ext_k.removeprefix("model."), ext_k.removeprefix("policy.")]
            matched = False
            for cand in candidates:
                if cand in cur_sd and cur_sd[cand].shape == ext_v.shape:
                    mapped_sd[cand] = ext_v
                    loaded_keys.append(cand)
                    matched = True
                    break
            if not matched:
                skipped_keys.append(ext_k)

        if mapped_sd:
            policy.load_state_dict(mapped_sd, strict=False)

    policy.to(device)
    policy.eval()
    return policy, {
        "format": meta["format"],
        "policy_type": target_type,
        "external_tensors": meta.get("num_tensors", 0),
        "loaded_keys": len(loaded_keys),
        "skipped_keys": len(skipped_keys),
        "stats_loaded": list(stats.keys()),
    }

