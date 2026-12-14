"""Standalone VLM + Flow-Matching Action Chunking Policy (zero lerobot dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .base import BasePolicy, BasePolicyConfig, register_policy


@dataclass
class VLMActionConfig(BasePolicyConfig):
    """Configuration for VLMActionPolicy, auto-populated from dataset schema."""

    policy_type: str = "vlm_action"
    chunk_size: int = 30
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    num_flow_steps: int = 10
    pretrained_vision: bool = False
    vision_backbone: str = "resnet18"  # "resnet18" | "siglip" | "vlm"
    siglip_model_id: str = "google/siglip-base-patch16-224"
    freeze_vision: bool = True
    vlm_model_id: Optional[str] = None  # optional HF text/VLM ID (e.g. HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
    freeze_vlm: bool = True
    vocab_size: int = 4096
    max_text_len: int = 32


class _SimpleTokenizer:
    """Deterministic word hash tokenizer (zero external download needed)."""

    def __init__(self, vocab_size: int = 4096, max_len: int = 32) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode_batch(self, texts: List[str], device: torch.device) -> torch.Tensor:
        ids = torch.zeros((len(texts), self.max_len), dtype=torch.long, device=device)
        for b, txt in enumerate(texts):
            tokens = (txt or "").strip().lower().split()[: self.max_len]
            for i, tok in enumerate(tokens):
                ids[b, i] = (sum(ord(c) * (j + 1) for j, c in enumerate(tok)) % (self.vocab_size - 1)) + 1
        return ids


@register_policy("vlm_action")
class VLMActionPolicy(BasePolicy):
    """Multi-camera Vision-Language-Action policy with Flow-Matching Action Chunking."""

    config_class = VLMActionConfig

    def __init__(self, config: VLMActionConfig, stats: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config, stats=stats)
        self.config: VLMActionConfig = config

        self.hf_tokenizer = None
        self.hf_text_model = None
        self.hf_vlm_model = None
        self.vision_backbone = None
        self.siglip_vision = None
        self._vision_mode = "resnet18"
        self._vision_input_size: Optional[tuple[int, int]] = None

        if config.vlm_model_id:
            from transformers import AutoModel, AutoTokenizer

            self.hf_tokenizer = AutoTokenizer.from_pretrained(config.vlm_model_id)
            if self.hf_tokenizer.pad_token is None and self.hf_tokenizer.eos_token is not None:
                self.hf_tokenizer.pad_token = self.hf_tokenizer.eos_token
            vlm = AutoModel.from_pretrained(config.vlm_model_id)
            if config.freeze_vlm:
                for p in vlm.parameters():
                    p.requires_grad = False
            if hasattr(vlm, "vision_model") and hasattr(vlm, "text_model"):
                self.hf_vlm_model = vlm
                self.hf_text_model = vlm.text_model
                lm_dim = getattr(vlm.config.text_config, "hidden_size", config.hidden_dim)
                if config.vision_backbone.lower() in ("resnet18", "vlm"):
                    self._vision_mode = "vlm"
                    vis_dim = getattr(vlm.config.vision_config, "hidden_size", 768)
                    vis_sz = int(getattr(vlm.config.vision_config, "image_size", 512))
                    self._vision_input_size = (vis_sz, vis_sz)
                    self.vision_proj = nn.Linear(vis_dim, config.hidden_dim)
            else:
                self.hf_text_model = vlm
                lm_dim = getattr(vlm.config, "hidden_size", config.hidden_dim)
            self.text_proj = nn.Linear(lm_dim, config.hidden_dim)
        else:
            self.tokenizer = _SimpleTokenizer(config.vocab_size, config.max_text_len)
            self.text_embed = nn.Embedding(config.vocab_size, config.hidden_dim)

        if self._vision_mode != "vlm":
            vb = config.vision_backbone.lower()
            if vb == "siglip":
                from transformers import SiglipVisionModel

                self._vision_mode = "siglip"
                self.siglip_vision = SiglipVisionModel.from_pretrained(config.siglip_model_id)
                if config.freeze_vision:
                    for p in self.siglip_vision.parameters():
                        p.requires_grad = False
                vis_dim = int(self.siglip_vision.config.hidden_size)
                vis_sz = int(self.siglip_vision.config.image_size)
                self._vision_input_size = (vis_sz, vis_sz)
                self.vision_proj = nn.Linear(vis_dim, config.hidden_dim)
            else:
                self._vision_mode = "resnet18"
                weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_vision else None
                resnet = tv_models.resnet18(weights=weights)
                self.vision_backbone = nn.Sequential(*list(resnet.children())[:-2])
                self.vision_proj = nn.Conv2d(512, config.hidden_dim, kernel_size=1)

        self.state_proj = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(enc_layer, num_layers=config.num_layers)

        self.time_embed = nn.Sequential(
            nn.Linear(1, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.action_in = nn.Linear(config.action_dim, config.hidden_dim)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.action_decoder = nn.TransformerDecoder(dec_layer, num_layers=config.num_layers)
        self.action_out = nn.Linear(config.hidden_dim, config.action_dim)

    def _encode_image(self, raw_img: torch.Tensor) -> torch.Tensor:
        if self._vision_mode in ("siglip", "vlm"):
            img = raw_img
            if self._vision_input_size is not None and img.shape[-2:] != self._vision_input_size:
                img = F.interpolate(img, size=self._vision_input_size, mode="bilinear", align_corners=False)
            pixel_values = (img - 0.5) * 2.0  # [0, 1] -> [-1, 1] for SigLIP / SmolVLM2
            v_mod = self.hf_vlm_model.vision_model if self._vision_mode == "vlm" else self.siglip_vision
            feats = v_mod(pixel_values=pixel_values).last_hidden_state
            return self.vision_proj(feats)
        img = self._prepare_image(raw_img)
        feat = self.vision_proj(self.vision_backbone(img))
        return feat.flatten(2).transpose(1, 2)

    def _encode_text(self, tasks: List[str], device: torch.device) -> torch.Tensor:
        if self.hf_tokenizer is not None and self.hf_text_model is not None:
            enc = self.hf_tokenizer(
                tasks, padding=True, truncation=True, max_length=self.config.max_text_len, return_tensors="pt"
            ).to(device)
            out = self.hf_text_model(**enc).last_hidden_state
            return self.text_proj(out)
        txt_ids = self.tokenizer.encode_batch(tasks, device)
        return self.text_embed(txt_ids)

    def _encode_context(self, images: Dict[str, torch.Tensor], state: torch.Tensor, tasks: List[str]) -> torch.Tensor:
        tokens = []
        for cam_key in self.config.camera_keys:
            if cam_key not in images:
                continue
            tokens.append(self._encode_image(images[cam_key]))

        tokens.append(self._encode_text(tasks, state.device))
        state_norm = self._norm(state, "observation.state")
        tokens.append(self.state_proj(state_norm).unsqueeze(1))

        ctx = torch.cat(tokens, dim=1)
        return self.context_encoder(ctx)

    def forward(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        action: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        ctx = self._encode_context(images, state, tasks)
        b = state.shape[0]
        target = self._norm(action, "action")
        noise = torch.randn_like(target)
        t = torch.rand((b, 1, 1), device=state.device, dtype=state.dtype)
        x_t = (1.0 - t) * noise + t * target
        v_target = target - noise

        t_emb = self.time_embed(t.squeeze(-1)).unsqueeze(1)
        act_tokens = self.action_in(x_t) + t_emb
        pred_v = self.action_out(self.action_decoder(act_tokens, ctx))
        return F.mse_loss(pred_v, v_target)

    @torch.inference_mode()
    def select_action_chunk(
        self,
        images: Dict[str, torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        ctx = self._encode_context(images, state, tasks)
        b = state.shape[0]
        x = torch.randn(
            (b, self.config.chunk_size, self.config.action_dim),
            device=state.device,
            dtype=state.dtype,
        )
        steps = self.config.num_flow_steps
        dt = 1.0 / steps
        for s in range(steps):
            t = torch.full((b, 1), s * dt, device=state.device, dtype=state.dtype)
            t_emb = self.time_embed(t).unsqueeze(1)
            v = self.action_out(self.action_decoder(self.action_in(x) + t_emb, ctx))
            x = x + dt * v
        return self._unnorm(x, "action")
