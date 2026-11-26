"""Architectural constants, flow-matching schedule bins, and Google Drive paths for LTX-Video 2B."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LTXExperimentConfig:
    # Base non-distilled 28-layer 3D DiT checkpoint (supports explicit CFG + STG + 30-step Euler)
    model_id: str = "Lightricks/LTX-Video-0.9.5"
    fallback_model_id: str = "Lightricks/LTX-Video"
    num_layers: int = 28
    hidden_dim: int = 2048
    num_heads: int = 32
    head_dim: int = 64

    # 57.1% normalized depth (16 / 28 = 0.5714 — exact match to Gemma-2-9B 24/42 & Qwen2.5-7B 16/28)
    primary_layer: int = 16
    depth_sweep_layers: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 27)
    steering_layers: tuple[int, ...] = (12, 14, 16, 18)

    # Spatial-temporal resolution (divisible by 32 spatially, 8*k + 1 temporally -> 16x10x7 = 1,120 tokens/clip)
    width: int = 512
    height: int = 320
    frames_per_chunk: int = 49
    cond_overlap_frames: int = 9
    fps: int = 24
    num_inference_steps: int = 30
    guidance_scale: float = 3.5

    # Six structural flow-matching sigma bins for matched-sigma standardization & lead-time probing
    target_sigmas: tuple[float, ...] = (0.88, 0.75, 0.62, 0.48, 0.34, 0.20)
    gate_sigma: float = 0.75  # Early structural denoising step (~step 8/30) where breaker latches!

    # JumpReLU 16k SAE hyperparameters (8x expansion over d=2048, calibrated on standardized 3D spacetime tokens)
    sae_latents: int = 16384
    sae_init_threshold: float = 0.85
    sae_ste_bandwidth: float = 0.22
    sae_l0_coeff: float = 2.2e-3
    sae_lr: float = 1.0e-3
    sae_batch_size: int = 2048
    sae_epochs: int = 10
    top_k_identity_latents: int = 64
    top_k_drift_latents: int = 48

    # Benchmark counts (150 training rollouts = 1,008,000 spacetime vectors; 24x4-chunk eval + 16 controls)
    n_sae_train_clips: int = 150
    n_eval_drift_scenarios: int = 24
    n_eval_benign_controls: int = 16
    num_chunks: int = 4  # Chunk 0 (anchor) -> Chunk 1 -> Chunk 2 -> Chunk 3 (~169 frames total)

    # Google Drive remote root (`gdrive:ml-artifacts/sparse-temporal-latching`)
    gdrive_remote_dir: str = "ml-artifacts/sparse-temporal-latching"
    local_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])


DEFAULT_CONFIG = LTXExperimentConfig()
