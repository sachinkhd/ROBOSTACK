"""Unified BasePolicy interface, normalization helpers, and policy registry."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from safetensors.torch import load_file, save_file

POLICY_REGISTRY: Dict[str, Tuple[Type["BasePolicyConfig"], Type["BasePolicy"]]] = {}


def register_policy(name: str):
    """Decorator to register a (Config, Policy) pair under `policy_type`."""

    def _wrap(cls: Type["BasePolicy"]):
        cfg_cls = cls.config_class
        POLICY_REGISTRY[name] = (cfg_cls, cls)
        return cls

    return _wrap


@dataclass
class BasePolicyConfig:
    policy_type: str = "base"
    state_dim: int = 7
    action_dim: int = 7
    camera_keys: List[str] = field(
        default_factory=lambda: ["observation.images.cam_global", "observation.images.cam_gripper"]
    )
    image_size: Tuple[int, int] = (256, 256)
    chunk_size: int = 30
    n_obs_steps: int = 1
    n_action_steps: Optional[int] = None
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-4
    scheduler_type: str = "cosine"
    warmup_steps: int = 0
    grad_clip_norm: float = 1.0
    normalization_mode: str = "mean_std"
    letterbox_resize: bool = False
    temporal_ensemble_coeff: Optional[float] = None
    push_to_hub: bool = False
    hub_repo_id: Optional[str] = None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BasePolicyConfig":
        d = dict(data)
        if "image_size" in d:
            d["image_size"] = tuple(d["image_size"])
        return cls(**d)


class BasePolicy(nn.Module, ABC):
    """Common interface for all RoboStack policies (ACT, Diffusion, VLMAction)."""

    config_class: Type[BasePolicyConfig] = BasePolicyConfig

    def __init__(self, config: BasePolicyConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.config = config
        self.stats = stats or {}

    def _norm(self, x: torch.Tensor, key: str) -> torch.Tensor:
        if key not in self.stats:
            return x
        mean = torch.tensor(self.stats[key]["mean"], dtype=x.dtype, device=x.device)
        std = torch.tensor(self.stats[key]["std"], dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def _unnorm(self, x: torch.Tensor, key: str) -> torch.Tensor:
        if key not in self.stats:
            return x
        mean = torch.tensor(self.stats[key]["mean"], dtype=x.dtype, device=x.device)
        std = torch.tensor(self.stats[key]["std"], dtype=x.dtype, device=x.device)
        return x * std + mean

    def _prepare_image(self, img: torch.Tensor) -> torch.Tensor:
        if img.shape[-2:] != self.config.image_size:
            return TF.resize(img, list(self.config.image_size), antialias=True)
        return img

    @abstractmethod
    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        """Return scalar training loss."""

    @abstractmethod
    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        """Predict `[B, chunk_size, action_dim]` in unnormalized robot units."""

    def build_processors(self):
        from ..processor import NormalizeStep, ProcessorPipeline, ResizeImageStep, UnnormalizeStep

        mode = getattr(self.config, "normalization_mode", "mean_std")
        letterbox = getattr(self.config, "letterbox_resize", False)
        pre = ProcessorPipeline([
            ResizeImageStep(size=self.config.image_size, letterbox=letterbox),
            NormalizeStep(stats=self.stats, mode=mode),
        ])
        post = ProcessorPipeline([
            UnnormalizeStep(stats=self.stats, mode=mode),
        ])
        return pre, post

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.config.save(out / "config.json")
        (out / "stats.json").write_text(json.dumps(self.stats, indent=2), encoding="utf-8")
        pre, post = self.build_processors()
        pre.save(out / "preprocessor.json")
        post.save(out / "postprocessor.json")
        save_file({k: v.cpu().contiguous() for k, v in self.state_dict().items()}, str(out / "model.safetensors"))
        return out


def make_policy(policy_type: str, stats: Optional[Dict[str, Any]] = None, **kwargs: Any) -> BasePolicy:
    key = policy_type.strip().lower()
    if key not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy '{policy_type}'. Available: {sorted(POLICY_REGISTRY.keys())}")
    cfg_cls, pol_cls = POLICY_REGISTRY[key]
    cfg = cfg_cls(policy_type=key, **kwargs)
    return pol_cls(cfg, stats=stats)


def load_policy(model_dir: str | Path, device: str = "cpu") -> BasePolicy:
    p = Path(model_dir)
    raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    ptype = raw_cfg.get("policy_type", "vlm_action")
    if ptype not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy_type '{ptype}' in {p / 'config.json'}")
    cfg_cls, pol_cls = POLICY_REGISTRY[ptype]
    cfg = cfg_cls.from_dict(raw_cfg)
    stats_p = p / "stats.json"
    stats = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.exists() else {}
    policy = pol_cls(cfg, stats=stats)
    policy.load_state_dict(load_file(str(p / "model.safetensors"), device=device))
    policy.to(device)
    policy.eval()
    return policy


def get_policy_schema(policy_type: str) -> List[Dict[str, Any]]:
    """Return all configurable fields, types, and defaults for a RoboStack policy."""
    key = policy_type.strip().lower()
    if key not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy '{policy_type}'. Available: {sorted(POLICY_REGISTRY.keys())}")
    cfg_cls, _ = POLICY_REGISTRY[key]
    defaults = cfg_cls()
    out: List[Dict[str, Any]] = []
    for f in fields(cfg_cls):
        out.append({
            "name": f.name,
            "type": str(f.type),
            "default": getattr(defaults, f.name),
        })
    return out

