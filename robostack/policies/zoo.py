"""RoboStack Model Zoo: 25 latest Robot Learning & VLA models with hardware specs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from .base import POLICY_REGISTRY


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str  # Imitation | Diffusion | Lightweight VLA | Foundation VLA | RL/MPC
    vram_gb: int
    supports_language: bool
    supports_bimanual: bool
    default_pretrained: Optional[str]
    description: str


MODEL_ZOO: Dict[str, ModelSpec] = {
    "vlm_action": ModelSpec("vlm_action", "RoboStack VLM-Action", "Lightweight VLA", 6, True, True, None, "Native Flow-Matching VLA with optional HuggingFace LM/VLM backbone"),
    "act": ModelSpec("act", "ACT (Action Chunking Transformer)", "Imitation", 4, False, True, None, "CVAE + Transformer action chunking for fast bimanual/single-arm imitation"),
    "diffusion": ModelSpec("diffusion", "Diffusion Policy (DDIM)", "Diffusion", 6, False, True, None, "Cosine-schedule conditional diffusion with fast DDIM sampling"),
    "vqbet": ModelSpec("vqbet", "VQ-BeT", "Imitation", 4, False, True, None, "Vector-Quantized Behavior Transformer with residual action codebook"),
    "multi_task_dit": ModelSpec("multi_task_dit", "Multi-Task DiT", "Diffusion", 8, True, True, None, "Language-conditioned Diffusion Transformer for multi-task manipulation"),
    "smolvla": ModelSpec("smolvla", "SmolVLA", "Lightweight VLA", 8, True, True, "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "Compact 500M VLM + Flow-Matching Action Expert"),
    "xvla": ModelSpec("xvla", "X-VLA", "Lightweight VLA", 12, True, True, None, "Cross-embodiment compact VLA"),
    "evo1": ModelSpec("evo1", "Evo-1", "Lightweight VLA", 12, True, True, None, "Unified vision-language-action architecture"),
    "eo1": ModelSpec("eo1", "EO-1", "Lightweight VLA", 12, True, True, None, "Embodied one-stage VLA"),
    "fastwam": ModelSpec("fastwam", "Faster-WAM", "Lightweight VLA", 10, True, True, None, "Fast world-action model for real-time control"),
    "octo": ModelSpec("octo", "Octo (Small / Base)", "Lightweight VLA", 8, True, True, "rail-berkeley/octo-base-1.5", "Generalist transformer policy supporting language & goal images"),
    "tdmpc": ModelSpec("tdmpc", "TD-MPC2", "RL/MPC", 4, False, False, None, "Temporal Difference Model Predictive Control"),
    "gaussian_actor": ModelSpec("gaussian_actor", "Gaussian Actor", "RL/MPC", 2, False, True, None, "Lightweight stochastic continuous control policy"),
    "pi0": ModelSpec("pi0", "Pi0 (Physical Intelligence)", "Foundation VLA", 24, True, True, "lerobot/pi0", "3B+ PaliGemma + Flow-Matching generalist VLA"),
    "pi05": ModelSpec("pi05", "Pi0.5", "Foundation VLA", 24, True, True, "lerobot/pi05", "Open-world generalization upgrade of Pi0"),
    "pi0_fast": ModelSpec("pi0_fast", "Pi0-FAST", "Foundation VLA", 24, True, True, "lerobot/pi0fast_base", "Autoregressive DCT-tokenized Pi0"),
    "groot": ModelSpec("groot", "NVIDIA Isaac GR00T N1.5", "Foundation VLA", 24, True, True, "nvidia/GR00T-N1.5-3B", "Cross-embodiment humanoid & manipulator foundation VLA"),
    "openvla": ModelSpec("openvla", "OpenVLA / OpenVLA-OFT", "Foundation VLA", 24, True, False, "openvla/openvla-7b", "7B Llama-2 + Prismatic vision generalist VLA"),
    "molmoact2": ModelSpec("molmoact2", "AI2 MolmoAct2", "Foundation VLA", 24, True, True, None, "Action reasoning model with spatial grounding"),
    "vla_jepa": ModelSpec("vla_jepa", "VLA-JEPA", "Foundation VLA", 16, True, True, None, "Joint-Embedding Predictive Architecture for robotics"),
    "lingbot_va": ModelSpec("lingbot_va", "LingBot-VA", "Foundation VLA", 16, True, True, None, "Language-guided bimanual manipulation VLA"),
    "wall_x": ModelSpec("wall_x", "Wall-X", "Foundation VLA", 16, True, True, None, "Cross-embodiment manipulation policy"),
    "rtc": ModelSpec("rtc", "RTC (Real-Time Chunking)", "Diffusion", 12, True, True, None, "Asynchronous real-time action chunking"),
    "rdt_1b": ModelSpec("rdt_1b", "RDT-1B", "Foundation VLA", 24, True, True, "robotics-diffusion-transformer/rdt-1b", "1B Diffusion Transformer for bimanual manipulation"),
    "spatialvla": ModelSpec("spatialvla", "SpatialVLA", "Foundation VLA", 16, True, True, "IPEC-COMMUNITY/spatialvla-4b-224-pt", "3D spatial-encoding Vision-Language-Action model"),
}


def list_models(
    family: Optional[str] = None,
    max_vram_gb: Optional[int] = None,
    only_implemented: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for spec in MODEL_ZOO.values():
        implemented = spec.id in POLICY_REGISTRY
        if only_implemented and not implemented:
            continue
        if family and spec.family.lower() != family.lower():
            continue
        if max_vram_gb is not None and spec.vram_gb > max_vram_gb:
            continue
        d = asdict(spec)
        d["implemented"] = implemented
        out.append(d)
    return out

