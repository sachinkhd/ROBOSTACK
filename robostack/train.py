"""Standalone training runner for all 25 RoboStack policies with full parameter support."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.augment import ImageAugmenterStep
from .data.dataset import RoboDataset
from .policies import POLICY_REGISTRY, load_external_checkpoint, load_policy, make_policy


def _collate_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    cam_keys = list(items[0]["images"].keys())
    images = {k: torch.stack([it["images"][k] for it in items], dim=0) for k in cam_keys}
    return {
        "images": images,
        "state": torch.stack([it["state"] for it in items], dim=0),
        "action": torch.stack([it["action"] for it in items], dim=0),
        "task": [it["task"] for it in items],
    }


def _save_checkpoint(policy, opt, sched, step: int, precision: str, ckpt_dir: Path) -> Path:
    policy.save_pretrained(ckpt_dir)
    torch.save(
        {"step": step, "precision": precision, "optimizer": opt.state_dict(), "scheduler": sched.state_dict()},
        ckpt_dir / "training_state.pt",
    )
    return ckpt_dir


def _build_scheduler(opt, scheduler_type: str, total_steps: int, warmup_steps: int, lr: float):
    def lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        if scheduler_type == "constant":
            return 1.0
        if scheduler_type == "linear":
            return max(0.05, 1.0 - 0.95 * progress)
        # cosine default
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train(
    dataset_root: str | Path,
    output_dir: str | Path,
    policy_type: str = "vlm_action",
    steps: int = 100,
    batch_size: int = 8,
    lr: float = 1e-4,
    chunk_size: int = 30,
    image_size: Tuple[int, int] = (256, 256),
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_episodes: Optional[int] = None,
    pretrained_vision: bool = False,
    save_freq: int = 0,
    resume_from: Optional[str | Path] = None,
    pretrained: Optional[str | Path] = None,
    precision: str = "no",
    seed: int = 42,
    num_workers: int = 0,
    augment: bool = False,
    policy_overrides: Optional[Dict[str, Any]] = None,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds = RoboDataset(
        root=dataset_root,
        chunk_size=chunk_size,
        image_size=image_size,
        max_episodes=max_episodes,
    )

    overrides = dict(policy_overrides or {})
    if resume_from:
        ckpt_path = Path(resume_from)
        policy = load_policy(ckpt_path, device=device)
        policy.train()
    elif pretrained:
        policy, report = load_external_checkpoint(
            pretrained,
            policy_type=policy_type,
            device=device,
            stats_override=ds.stats,
            state_dim_override=ds.schema.state_dim,
            action_dim_override=ds.schema.action_dim,
            camera_keys_override=ds.schema.camera_keys,
        )
        print(f"[pretrained] loaded {report['loaded_keys']} tensors from {pretrained} (stats={report['stats_loaded']})")
        policy.train()
    else:
        policy_kwargs = {
            "stats": ds.stats,
            "state_dim": ds.schema.state_dim,
            "action_dim": ds.schema.action_dim,
            "camera_keys": ds.schema.camera_keys,
            "image_size": image_size,
            "chunk_size": chunk_size,
            "optimizer_lr": lr,
            "pretrained_vision": pretrained_vision,
        }
        policy_kwargs.update(overrides)
        policy = make_policy(policy_type=policy_type, **policy_kwargs).to(device)
        policy.train()

    cfg = policy.config
    opt_lr = float(getattr(cfg, "optimizer_lr", lr))
    wd = float(getattr(cfg, "optimizer_weight_decay", 1e-4))
    grad_clip = float(getattr(cfg, "grad_clip_norm", 1.0))
    sched_type = str(getattr(cfg, "scheduler_type", "cosine"))
    warmup = int(getattr(cfg, "warmup_steps", 0))

    opt = torch.optim.AdamW(policy.parameters(), lr=opt_lr, weight_decay=wd)
    sched = _build_scheduler(opt, sched_type, steps, warmup, opt_lr)

    step = 0
    if resume_from:
        state_file = Path(resume_from) / "training_state.pt"
        if state_file.exists():
            st = torch.load(state_file, map_location=device)
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            step = int(st.get("step", 0))

    prec = precision.strip().lower()
    use_cuda = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else None)
    amp_enabled = use_cuda and amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and prec == "fp16"))
    aug_step = ImageAugmenterStep() if augment else None

    loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(ds)),
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_collate_batch,
    )
    out_root = Path(output_dir)
    t0 = time.perf_counter()

    while step < steps:
        for batch in loader:
            imgs = {k: v.to(device) for k, v in batch["images"].items()}
            if aug_step is not None:
                imgs = aug_step({"images": imgs})["images"]
            state = batch["state"].to(device)
            action = batch["action"].to(device)

            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=amp_enabled):
                loss = policy(imgs, state, action, batch["task"])

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()

            step += 1
            if step == 1 or step % 10 == 0 or step == steps:
                cur_lr = sched.get_last_lr()[0]
                elapsed = time.perf_counter() - t0
                print(
                    f"[{policy.config.policy_type}|{prec}] step {step}/{steps} | "
                    f"loss={loss.item():.4f} | lr={cur_lr:.2e} | {elapsed:.1f}s"
                )
            if save_freq > 0 and step % save_freq == 0 and step < steps:
                _save_checkpoint(policy, opt, sched, step, prec, out_root / f"checkpoint_{step:06d}")
            if step >= steps:
                break

    return _save_checkpoint(policy, opt, sched, step, prec, out_root / "checkpoint_last")
