"""Composable, JSON-serializable Pre/Post Processor Pipeline for RoboStack."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Type

STEP_REGISTRY: Dict[str, Type["ProcessorStep"]] = {}


def register_step(name: str):
    def _wrap(cls: Type["ProcessorStep"]):
        cls.step_name = name
        STEP_REGISTRY[name] = cls
        return cls

    return _wrap


class ProcessorStep(ABC):
    step_name: str = "base"

    @abstractmethod
    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]: ...

    def get_config(self) -> Dict[str, Any]:
        return {}

    def to_dict(self) -> Dict[str, Any]:
        return {"step": self.step_name, "config": self.get_config()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProcessorStep":
        name = data["step"]
        if name not in STEP_REGISTRY:
            raise ValueError(f"Unknown processor step '{name}'")
        return STEP_REGISTRY[name](**(data.get("config") or {}))


class ProcessorPipeline:
    """Runs an ordered list of ProcessorSteps and serializes cleanly to JSON."""

    def __init__(self, steps: List[ProcessorStep] | None = None) -> None:
        self.steps: List[ProcessorStep] = list(steps or [])

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(batch)
        for step in self.steps:
            out = step(out)
        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"steps": [s.to_dict() for s in self.steps]}
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ProcessorPipeline":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([ProcessorStep.from_dict(item) for item in payload.get("steps", [])])

