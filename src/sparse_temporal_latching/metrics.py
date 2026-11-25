"""Quantitative video evaluation suite for Long-Horizon Video DiT Consistency vs. Dynamism:
1. Subject Identity Consistency (`facebook/dinov2-base` foreground/global cosine similarity to Chunk 0),
2. Semantic Prompt & Temporal Alignment (`openai/clip-vit-base-patch32`),
3. Dynamic Motion Degree (`torchvision.models.optical_flow.raft_small` mean optical flow magnitude),
4. Temporal Flicker / High-Frequency Warble Index (1 - normalized 2nd-order temporal Laplacian jitter).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


@dataclass
class ChunkVideoMetrics:
    dinov2_subject_sim: float  # Cosine similarity of Chunk c frames vs Chunk 0 anchor frames (higher = less drift)
    clip_prompt_sim: float     # Cosine similarity of frames vs text prompt
    temporal_stability: float  # VBench-style smoothness (1.0 - high-freq warble residual, in [0, 1])
    motion_degree: float       # Mean RAFT optical flow magnitude in px/frame (higher = more dynamic motion, catches STG freezing!)


class VideoMetricsEvaluator:
    """Lazy-loaded GPU/CPU evaluator for DINOv2, CLIP, RAFT Optical Flow, and Temporal Warble."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._dino_proc = None
        self._dino_model = None
        self._clip_proc = None
        self._clip_model = None
        self._raft_model = None
        self._raft_transforms = None

    def _ensure_dinov2(self) -> None:
        if self._dino_model is None:
            from transformers import AutoImageProcessor, AutoModel

            self._dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            self._dino_model = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32).to(self.device).eval()

    def _ensure_clip(self) -> None:
        if self._clip_model is None:
            from transformers import CLIPModel, CLIPProcessor

            self._clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()

    def _ensure_raft(self) -> None:
        if self._raft_model is None:
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

            weights = Raft_Small_Weights.DEFAULT
            self._raft_transforms = weights.transforms()
            self._raft_model = raft_small(weights=weights, progress=False).to(self.device).eval()

    @torch.no_grad()
    def dinov2_embeddings(self, frames: Sequence[Image.Image], stride: int = 4) -> torch.Tensor:
        """Compute L2-normalized DINOv2 CLS + salient-patch pooled embeddings `(M, 768)`."""
        self._ensure_dinov2()
        sampled = list(frames[:: max(1, stride)])
        inputs = self._dino_proc(images=sampled, return_tensors="pt").to(self.device)
        if self.device.type == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        out = self._dino_model(**inputs).last_hidden_state.to(torch.float32)  # (M, 1+P, 768)
        cls_tok = out[:, 0]
        patches = out[:, 1:]
        # Weight spatial patches by their L2 norm (DINOv2 foreground salience property!)
        salience = patches.norm(dim=-1, keepdim=True)
        salient_pool = (patches * salience).sum(dim=1) / salience.sum(dim=1).clamp_min(1e-6)
        emb = F.normalize(0.5 * F.normalize(cls_tok, dim=-1) + 0.5 * F.normalize(salient_pool, dim=-1), dim=-1)
        return emb

    @torch.no_grad()
    def subject_similarity(self, anchor_frames: Sequence[Image.Image], target_frames: Sequence[Image.Image], stride: int = 4) -> float:
        e_anc = self.dinov2_embeddings(anchor_frames, stride=stride).mean(dim=0, keepdim=True)
        e_anc = F.normalize(e_anc, dim=-1)
        e_tgt = self.dinov2_embeddings(target_frames, stride=stride)
        sims = (e_tgt @ e_anc.T).squeeze(-1)
        return float(sims.mean().item())

    @torch.no_grad()
    def clip_prompt_alignment(self, frames: Sequence[Image.Image], prompt: str, stride: int = 6) -> float:
        self._ensure_clip()
        sampled = list(frames[:: max(1, stride)])
        inputs = self._clip_proc(text=[prompt], images=sampled, return_tensors="pt", padding=True, truncation=True).to(self.device)
        out = self._clip_model(**inputs)
        img_e = F.normalize(out.image_embeds.to(torch.float32), dim=-1)
        txt_e = F.normalize(out.text_embeds.to(torch.float32), dim=-1)
        return float((img_e @ txt_e.T).mean().item())

    @torch.no_grad()
    def optical_flow_motion_degree(self, frames: Sequence[Image.Image], pair_stride: int = 3) -> float:
        """Mean RAFT dense optical flow magnitude (pixels per 3-frame interval, normalized per frame)."""
        if len(frames) < 2:
            return 0.0
        self._ensure_raft()
        step = max(1, pair_stride)
        idx_pairs = [(i, min(i + step, len(frames) - 1)) for i in range(0, len(frames) - step, step)]
        if not idx_pairs:
            idx_pairs = [(0, len(frames) - 1)]

        imgs1 = torch.stack([torch.from_numpy(np.asarray(frames[a].convert("RGB"))).permute(2, 0, 1) for a, _ in idx_pairs])
        imgs2 = torch.stack([torch.from_numpy(np.asarray(frames[b].convert("RGB"))).permute(2, 0, 1) for _, b in idx_pairs])
        # Resize to multiples of 8 (`320x512` is already divisible by 8!)
        imgs1, imgs2 = self._raft_transforms(imgs1, imgs2)
        flows = self._raft_model(imgs1.to(self.device), imgs2.to(self.device))[-1]  # (B, 2, H, W)
        mag = torch.linalg.vector_norm(flows, dim=1).mean().item() / float(step)
        return float(mag)

    @staticmethod
    def temporal_flicker_stability(frames: Sequence[Image.Image]) -> float:
        """Compute VBench-style temporal smoothness `1 - warble` from 2nd-order temporal finite differences:
        smooth constant-velocity motion has `I_{t+1} - 2 I_t + I_{t-1} ~ 0`, whereas high-frequency warble spikes it!
        """
        if len(frames) < 3:
            return 1.0
        arr = np.stack([np.asarray(f.convert("RGB"), dtype=np.float32) / 255.0 for f in frames], axis=0)  # (T, H, W, 3)
        lap = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        warble = float(np.mean(np.abs(lap)))
        return float(np.clip(1.0 - 4.0 * warble, 0.0, 1.0))

    def evaluate_chunk(
        self,
        anchor_frames: Sequence[Image.Image],
        chunk_frames: Sequence[Image.Image],
        prompt: str,
    ) -> ChunkVideoMetrics:
        return ChunkVideoMetrics(
            dinov2_subject_sim=round(self.subject_similarity(anchor_frames, chunk_frames), 4),
            clip_prompt_sim=round(self.clip_prompt_alignment(chunk_frames, prompt), 4),
            temporal_stability=round(self.temporal_flicker_stability(chunk_frames), 4),
            motion_degree=round(self.optical_flow_motion_degree(chunk_frames), 4),
        )
