"""Edge deployment export (TorchScript / ONNX) for RoboStack policies."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from .policies import load_policy


class _TraceableChunkWrapper(nn.Module):
    """Wraps a BasePolicy for fixed-signature TorchScript / ONNX tracing."""

    def __init__(self, policy: nn.Module, camera_keys: list[str], task: str = "perform task") -> None:
        super().__init__()
        self.policy = policy
        self.camera_keys = camera_keys
        self.task = task

    def forward(self, state: torch.Tensor, *cam_tensors: torch.Tensor) -> torch.Tensor:
        images = {k: t for k, t in zip(self.camera_keys, cam_tensors)}
        return self.policy.select_action_chunk(images, state, [self.task] * state.shape[0])


def export_edge(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    fmt: str = "torchscript",
    device: str = "cpu",
    task: str = "perform task",
) -> Path:
    """Export a RoboStack checkpoint to TorchScript (`model.pt`) or ONNX (`model.onnx`)."""
    ckpt = Path(checkpoint_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    policy = load_policy(ckpt, device=device)
    cfg = policy.config
    wrapper = _TraceableChunkWrapper(policy, list(cfg.camera_keys), task=task).eval()

    dummy_state = torch.zeros((1, cfg.state_dim), device=device)
    dummy_cams = tuple(
        torch.zeros((1, 3, cfg.image_size[0], cfg.image_size[1]), device=device)
        for _ in cfg.camera_keys
    )

    for meta_file in ("config.json", "stats.json"):
        src = ckpt / meta_file
        if src.exists():
            shutil.copy2(src, out / meta_file)

    fmt_l = fmt.strip().lower()
    if fmt_l == "torchscript":
        traced = torch.jit.trace(wrapper, (dummy_state, *dummy_cams), check_trace=False)
        dest = out / "model.pt"
        traced.save(str(dest))
        return dest

    if fmt_l == "onnx":
        dest = out / "model.onnx"
        input_names = ["state"] + [f"cam_{i}" for i in range(len(dummy_cams))]
        torch.onnx.export(
            wrapper,
            (dummy_state, *dummy_cams),
            str(dest),
            input_names=input_names,
            output_names=["action_chunk"],
            opset_version=17,
        )
        return dest

    raise ValueError(f"Unsupported export format '{fmt}'. Choose 'torchscript' or 'onnx'.")

