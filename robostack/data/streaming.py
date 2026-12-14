"""Streaming HuggingFace Hub Dataset (IterableDataset) for RoboStack."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, Optional, Tuple

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from .schema import DatasetSchema


class StreamingHubDataset(IterableDataset):
    """Streams Parquet state/action chunks directly from a HuggingFace Hub dataset repo."""

    def __init__(
        self,
        repo_id: str,
        chunk_size: int = 16,
        max_samples: Optional[int] = None,
        revision: Optional[str] = None,
    ) -> None:
        self.repo_id = repo_id
        self.chunk_size = chunk_size
        self.max_samples = max_samples
        self.revision = revision

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info_p = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset", revision=self.revision)
        info = json.loads(open(info_p, encoding="utf-8").read())
        schema = DatasetSchema.from_info(info)

        files = api.list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision)
        parquet_files = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))

        yielded = 0
        for pf in parquet_files:
            local_pf = hf_hub_download(self.repo_id, pf, repo_type="dataset", revision=self.revision)
            tbl = pq.read_table(local_pf, columns=["observation.state", "action", "episode_index"]).to_pydict()
            n = len(tbl["episode_index"])
            states = torch.tensor(tbl["observation.state"], dtype=torch.float32)
            actions = torch.tensor(tbl["action"], dtype=torch.float32)
            for i in range(n):
                ep = tbl["episode_index"][i]
                end = i
                while end + 1 < n and tbl["episode_index"][end + 1] == ep and (end - i + 1) < self.chunk_size:
                    end += 1
                idxs = [min(i + j, end) for j in range(self.chunk_size)]
                yield {
                    "schema": schema,
                    "state": states[i],
                    "action": actions[idxs],
                    "episode_index": int(ep),
                }
                yielded += 1
                if self.max_samples is not None and yielded >= self.max_samples:
                    return

