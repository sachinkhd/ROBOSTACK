"""Built-in Pre/Post Processor steps: Rename, Resize/Letterbox, Normalize, Unnormalize, RelativeAction, Device."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from .pipeline import ProcessorStep, register_step


@register_step("rename")
class RenameStep(ProcessorStep):
    def __init__(self, rename_map: Optional[Dict[str, str]] = None) -> None:
        self.rename_map = dict(rename_map or {})

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if not self.rename_map:
            return batch
        out = dict(batch)
        if "images" in out and isinstance(out["images"], dict):
            out["images"] = {self.rename_map.get(k, k): v for k, v in out["images"].items()}
        for old_k, new_k in self.rename_map.items():
            if old_k in out:
                out[new_k] = out.pop(old_k)
        return out

    def get_config(self) -> Dict[str, Any]:
        return {"rename_map": self.rename_map}


@register_step("resize_image")
class ResizeImageStep(ProcessorStep):
    """Resize all camera images to `(H, W)` with optional aspect-preserving letterbox padding."""

    def __init__(self, size: Tuple[int, int] = (256, 256), letterbox: bool = False) -> None:
        self.size = (int(size[0]), int(size[1]))
        self.letterbox = bool(letterbox)

    def _transform(self, img: torch.Tensor) -> torch.Tensor:
        th, tw = self.size
        if img.shape[-2:] == (th, tw):
            return img
        if not self.letterbox:
            return TF.resize(img, [th, tw], antialias=True)
        h, w = img.shape[-2], img.shape[-1]
        scale = min(th / h, tw / w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = TF.resize(img, [nh, nw], antialias=True)
        pad_top = (th - nh) // 2
        pad_bottom = th - nh - pad_top
        pad_left = (tw - nw) // 2
        pad_right = tw - nw - pad_left
        return F.pad(resized, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        if "images" in out and isinstance(out["images"], dict):
            out["images"] = {k: self._transform(v) for k, v in out["images"].items()}
        for k, v in list(out.items()):
            if k.startswith("observation.images.") and isinstance(v, torch.Tensor):
                out[k] = self._transform(v)
        return out

    def get_config(self) -> Dict[str, Any]:
        return {"size": list(self.size), "letterbox": self.letterbox}


@register_step("normalize")
class NormalizeStep(ProcessorStep):
    """Normalize tensors using mean_std, min_max, or q01_q99 from stats."""

    def __init__(self, stats: Optional[Dict[str, Any]] = None, mode: str = "mean_std") -> None:
        self.stats = stats or {}
        self.mode = mode

    def _apply(self, x: torch.Tensor, key: str) -> torch.Tensor:
        if key not in self.stats:
            return x
        st = self.stats[key]
        if self.mode == "min_max" and "min" in st and "max" in st:
            lo = torch.tensor(st["min"], dtype=x.dtype, device=x.device)
            hi = torch.tensor(st["max"], dtype=x.dtype, device=x.device)
            return 2.0 * (x - lo) / torch.clamp(hi - lo, min=1e-6) - 1.0
        if self.mode == "q01_q99" and "q01" in st and "q99" in st:
            lo = torch.tensor(st["q01"], dtype=x.dtype, device=x.device)
            hi = torch.tensor(st["q99"], dtype=x.dtype, device=x.device)
            return 2.0 * (x - lo) / torch.clamp(hi - lo, min=1e-6) - 1.0
        mean = torch.tensor(st["mean"], dtype=x.dtype, device=x.device)
        std = torch.tensor(st["std"], dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        if "state" in out and isinstance(out["state"], torch.Tensor):
            out["state"] = self._apply(out["state"], "observation.state")
        if "observation.state" in out and isinstance(out["observation.state"], torch.Tensor):
            out["observation.state"] = self._apply(out["observation.state"], "observation.state")
        if "action" in out and isinstance(out["action"], torch.Tensor):
            out["action"] = self._apply(out["action"], "action")
        return out

    def get_config(self) -> Dict[str, Any]:
        return {"stats": self.stats, "mode": self.mode}


@register_step("unnormalize")
class UnnormalizeStep(ProcessorStep):
    """Reverse NormalizeStep on predicted actions."""

    def __init__(self, stats: Optional[Dict[str, Any]] = None, mode: str = "mean_std") -> None:
        self.stats = stats or {}
        self.mode = mode

    def _apply(self, x: torch.Tensor, key: str) -> torch.Tensor:
        if key not in self.stats:
            return x
        st = self.stats[key]
        if self.mode == "min_max" and "min" in st and "max" in st:
            lo = torch.tensor(st["min"], dtype=x.dtype, device=x.device)
            hi = torch.tensor(st["max"], dtype=x.dtype, device=x.device)
            return 0.5 * (x + 1.0) * torch.clamp(hi - lo, min=1e-6) + lo
        if self.mode == "q01_q99" and "q01" in st and "q99" in st:
            lo = torch.tensor(st["q01"], dtype=x.dtype, device=x.device)
            hi = torch.tensor(st["q99"], dtype=x.dtype, device=x.device)
            return 0.5 * (x + 1.0) * torch.clamp(hi - lo, min=1e-6) + lo
        mean = torch.tensor(st["mean"], dtype=x.dtype, device=x.device)
        std = torch.tensor(st["std"], dtype=x.dtype, device=x.device)
        return x * std + mean

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        if "action" in out and isinstance(out["action"], torch.Tensor):
            out["action"] = self._apply(out["action"], "action")
        return out

    def get_config(self) -> Dict[str, Any]:
        return {"stats": self.stats, "mode": self.mode}


@register_step("relative_action")
class RelativeActionStep(ProcessorStep):
    """Convert absolute target actions to relative deltas (`action - state`)."""

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        state = out.get("state", out.get("observation.state"))
        if isinstance(state, torch.Tensor) and isinstance(out.get("action"), torch.Tensor):
            ref = state.unsqueeze(-2) if out["action"].ndim == state.ndim + 1 else state
            d = min(ref.shape[-1], out["action"].shape[-1])
            act = out["action"].clone()
            act[..., :d] = act[..., :d] - ref[..., :d]
            out["action"] = act
        return out


@register_step("absolute_action")
class AbsoluteActionStep(ProcessorStep):
    """Convert relative action deltas back to absolute joint targets (`action + state`)."""

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        state = out.get("state", out.get("observation.state"))
        if isinstance(state, torch.Tensor) and isinstance(out.get("action"), torch.Tensor):
            ref = state.unsqueeze(-2) if out["action"].ndim == state.ndim + 1 else state
            d = min(ref.shape[-1], out["action"].shape[-1])
            act = out["action"].clone()
            act[..., :d] = act[..., :d] + ref[..., :d]
            out["action"] = act
        return out


@register_step("device")
class DeviceStep(ProcessorStep):
    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        for k, v in list(out.items()):
            if isinstance(v, torch.Tensor):
                out[k] = v.to(self.device)
            elif k == "images" and isinstance(v, dict):
                out[k] = {ck: cv.to(self.device) for ck, cv in v.items()}
        return out

    def get_config(self) -> Dict[str, Any]:
        return {"device": self.device}

