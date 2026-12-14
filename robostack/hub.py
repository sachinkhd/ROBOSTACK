"""HuggingFace Hub push/pull integration for RoboStack datasets & models (zero lerobot)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def push_to_hub(
    local_dir: str | Path,
    repo_id: str,
    repo_type: str = "dataset",
    private: bool = False,
    token: Optional[str] = None,
    commit_message: str = "Upload via RoboStack",
) -> str:
    """Upload a local dataset or checkpoint directory to HuggingFace Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"


def pull_from_hub(
    repo_id: str,
    local_dir: str | Path,
    repo_type: str = "dataset",
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """Download a dataset or model checkpoint from HuggingFace Hub to `local_dir`."""
    from huggingface_hub import snapshot_download

    out = Path(local_dir)
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        local_dir=str(out),
        token=token,
    )
    return out

