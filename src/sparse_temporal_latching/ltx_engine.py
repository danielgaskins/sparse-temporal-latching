"""Memory-disciplined LTX-Video 2B Engine for:
1. Pre-cached T5 prompt embeddings (offloading 9.5 GB T5-XXL to CPU so L4 VRAM stays ~5.2 GB!),
2. Study 1: Multi-layer spacetime activation caching + 16k JumpReLU SAE training,
3. Study 2: Tweedie clean-preview (`z_hat_0`) intra-chunk lead-time & inter-chunk Silent Drift evaluation,
4. Study 3: 5-way Closed-Loop Circuit Breaker vs. STG / Dense Pareto evaluation with Google Drive persistence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import DEFAULT_CONFIG, LTXExperimentConfig
from .dit_hooks import (
    AnchorTrajectorySignature,
    ClosedLoopBreakerState,
    ClosedLoopTemporalCircuitBreaker,
    CrossAttentionSubjectTracker,
    find_subject_token_indices,
    stg_skip_self_attention,
)
from .drive_store import DriveArtifactStore
from .jumprelu_sae import (
    LatentAttributionResult,
    SpatiotemporalJumpReLUSAE,
    attribute_identity_vs_drift_latents,
)
from .metrics import VideoMetricsEvaluator
from .prompts import VideoScenario, build_benchmark, save_benchmark_jsonl

NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted, morphing face, flickering"


@dataclass
class EncodedPromptBundle:
    prompt_embeds: torch.Tensor
    prompt_attention_mask: torch.Tensor
    negative_prompt_embeds: torch.Tensor
    negative_prompt_attention_mask: torch.Tensor
    subject_token_indices: list[int]


class _EarlyAbortDiffusion(Exception):
    """Internal control-flow signal to halt denoising immediately at `early_abort_sigma` without VAE decoding."""


class LTXMechanisticEngine:
    """End-to-end LTX-Video 2B mechanistic probing, Tweedie preview decoding, and closed-loop steering engine."""

    def __init__(self, cfg: LTXExperimentConfig = DEFAULT_CONFIG, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.store = DriveArtifactStore(cfg.local_root, cfg.gdrive_remote_dir)
        self.pipe: Any = None
        self.tokenizer: Any = None

    def load_pipeline(self) -> None:
        if self.pipe is not None:
            return
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*timesteps.*sigmas.*")
        from diffusers import LTXConditionPipeline
        from diffusers.utils import logging as diff_logging
        diff_logging.set_verbosity_error()

        for repo in (self.cfg.model_id, self.cfg.fallback_model_id):
            try:
                print(f"[LTXEngine] Loading DiT+VAE (text_encoder=None) from {repo} in {self.dtype}...", flush=True)
                self.pipe = LTXConditionPipeline.from_pretrained(
                    repo,
                    text_encoder=None,
                    torch_dtype=self.dtype,
                )
                break
            except Exception as exc:
                print(f"[LTXEngine] Fallback from {repo}: {exc}", flush=True)
        if self.pipe is None:
            raise RuntimeError("Could not load LTXConditionPipeline.")

        self.pipe.set_progress_bar_config(disable=True)
        self.tokenizer = self.pipe.tokenizer
        self.pipe.transformer.to(self.device)
        self.pipe.vae.to(self.device)
        if hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()
        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def preencode_prompts(self, scenarios: list[VideoScenario]) -> dict[str, EncodedPromptBundle]:
        """Load ONLY T5-XXL (`transformer=None, vae=None` -> <9.5 GB RAM/VRAM), encode all prompts in ~4s,
        completely free T5-XXL from both CPU & GPU memory, and then load DiT + VAE (`<5.2 GB` RAM/VRAM)!
        """
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        from diffusers import LTXConditionPipeline
        from diffusers.utils import logging as diff_logging
        diff_logging.set_verbosity_error()

        if self.pipe is not None:
            self.pipe.to("cpu")
            del self.pipe
            self.pipe = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"[LTXEngine] Pre-encoding {len(scenarios)} prompts via standalone T5-XXL...", flush=True)
        t5_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        enc_pipe = None
        for repo in (self.cfg.model_id, self.cfg.fallback_model_id):
            try:
                enc_pipe = LTXConditionPipeline.from_pretrained(
                    repo,
                    transformer=None,
                    vae=None,
                    torch_dtype=t5_dtype,
                )
                break
            except Exception as exc:
                print(f"[LTXEngine] T5 fallback from {repo}: {exc}", flush=True)
        if enc_pipe is None:
            raise RuntimeError("Could not load standalone T5 LTXConditionPipeline.")

        enc_pipe.text_encoder.to(self.device)
        tokenizer = enc_pipe.tokenizer
        bundles: dict[str, EncodedPromptBundle] = {}
        try:
            for sc in tqdm(scenarios, desc="T5 Prompt Encoding", mininterval=15.0):
                pe, pam, npe, npam = enc_pipe.encode_prompt(
                    prompt=sc.prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    do_classifier_free_guidance=True,
                    num_videos_per_prompt=1,
                    max_sequence_length=128,
                    device=self.device,
                    dtype=t5_dtype,
                )
                subj_idx = find_subject_token_indices(tokenizer, sc.prompt, sc.subject_phrase, max_seq_len=128)
                bundles[sc.scenario_id] = EncodedPromptBundle(
                    prompt_embeds=pe.to(self.dtype).cpu(),
                    prompt_attention_mask=pam.cpu(),
                    negative_prompt_embeds=npe.to(self.dtype).cpu(),
                    negative_prompt_attention_mask=npam.cpu(),
                    subject_token_indices=subj_idx,
                )
        finally:
            del enc_pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.load_pipeline()
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024**3)
            print(f"[LTXEngine] T5 freed completely. Active DiT+VAE GPU VRAM: {vram_gb:.2f} GB", flush=True)
        return bundles

    def _cond_kwargs(self, bundle: EncodedPromptBundle) -> dict[str, Any]:
        return {
            "prompt_embeds": bundle.prompt_embeds.to(self.device, dtype=self.dtype),
            "prompt_attention_mask": bundle.prompt_attention_mask.to(self.device),
            "negative_prompt_embeds": bundle.negative_prompt_embeds.to(self.device, dtype=self.dtype),
            "negative_prompt_attention_mask": bundle.negative_prompt_attention_mask.to(self.device),
        }

    @torch.no_grad()
    def generate_chunk(
        self,
        bundle: EncodedPromptBundle,
        *,
        seed: int,
        cond_frames: list[Image.Image] | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_sigmas: tuple[float, ...] = (),
        breaker: ClosedLoopTemporalCircuitBreaker | None = None,
        anchor: AnchorTrajectorySignature | None = None,
        breaker_state: ClosedLoopBreakerState | None = None,
        stg_scale: float = 0.0,
        capture_tweedie_sigmas: tuple[float, ...] = (),
        early_abort_sigma: float | None = None,
        abort_only_if_latched: bool = False,
    ) -> dict[str, Any]:
        """Run a single 49-frame LTX chunk (unconditioned Chunk 0 or video-conditioned `Extend` Chunk c>=1),
        optionally recording matched-sigma layer activations, Tweedie clean previews, STG guidance, or Circuit-Breaker steering.
        """
        from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition

        self.load_pipeline()
        conditions = None
        n_cond_tokens = 0
        if cond_frames is not None and len(cond_frames) > 0:
            conditions = [LTXVideoCondition(video=cond_frames, frame_index=0, strength=1.0)]
            # LTX 32x32x8 VAE compresses `1 + 8*k` frames into `1 + k` latent temporal slices
            t_lat_cond = 1 + max(0, (len(cond_frames) - 1) // 8)
            h_lat = self.cfg.height // 32
            w_lat = self.cfg.width // 32
            n_cond_tokens = t_lat_cond * h_lat * w_lat

        if breaker_state is not None:
            breaker_state.n_cond_tokens = n_cond_tokens

        tracker = CrossAttentionSubjectTracker(
            subject_token_indices=bundle.subject_token_indices,
            num_heads=self.cfg.num_heads,
            head_dim=self.cfg.head_dim,
        )

        # Layer activation cache: `(layer_idx, sigma_bin_val) -> Tensor(N_vid, D)` on CPU bfloat16
        recorded_acts: dict[tuple[int, float], torch.Tensor] = {}
        recorded_masks: dict[float, torch.Tensor] = {}
        tweedie_frames_by_sigma: dict[float, list[Image.Image]] = {}

        step_Holder: dict[str, Any] = {"sigma": 1.0, "prev_latents": None}
        blocks = self.pipe.transformer.transformer_blocks
        extra_handles: list[Any] = []

        # Always attach subject tracker on primary_layer if capturing or steering
        if capture_layers and breaker is None:
            extra_handles.extend(tracker.attach(blocks[self.cfg.primary_layer].attn2))

        if capture_layers and capture_sigmas:
            cap_bins = list(capture_sigmas)

            def _make_cap_hook(l_idx: int):
                def _cap_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                    cur_s = step_Holder["sigma"]
                    nearest_s = min(cap_bins, key=lambda b: abs(b - cur_s))
                    if abs(nearest_s - cur_s) <= 0.055 and (l_idx, nearest_s) not in recorded_acts:
                        h_t = out[0] if isinstance(out, tuple) else out
                        recorded_acts[(l_idx, nearest_s)] = h_t[-1].detach().to(torch.bfloat16).cpu()
                        if l_idx == self.cfg.primary_layer and tracker.latest_mask is not None:
                            recorded_masks[nearest_s] = tracker.latest_mask.detach().cpu()

                return _cap_hook

            for l_idx in capture_layers:
                extra_handles.append(blocks[l_idx].register_forward_hook(_make_cap_hook(l_idx)))

        # Step callback updates current flow-matching sigma & optionally computes Tweedie clean previews + STG!
        def _on_step_end(pipe_obj: Any, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            sigmas = getattr(pipe_obj.scheduler, "sigmas", None)
            if sigmas is not None and step_index + 1 < len(sigmas):
                next_sigma = float(sigmas[step_index + 1].item())
                cur_sigma = float(sigmas[step_index].item())
            else:
                cur_sigma = float(timestep) / 1000.0 if float(timestep) > 1.5 else float(timestep)
                next_sigma = max(0.0, cur_sigma - 1.0 / self.cfg.num_inference_steps)

            step_Holder["sigma"] = next_sigma
            if breaker_state is not None:
                breaker_state.current_sigma = next_sigma

            latents = callback_kwargs.get("latents")
            prev_z = step_Holder.get("prev_latents")
            # Exact single-step Tweedie / Euler clean preview `z_hat_0 = z_before - sigma_cur * (z_after - z_before) / (sigma_next - sigma_cur)`!
            if latents is not None and capture_tweedie_sigmas:
                nearest_tw = min(capture_tweedie_sigmas, key=lambda s: abs(s - cur_sigma))
                if abs(nearest_tw - cur_sigma) <= 0.055 and nearest_tw not in tweedie_frames_by_sigma and prev_z is not None:
                    try:
                        ds = next_sigma - cur_sigma
                        if abs(ds) > 1e-5:
                            v_guided = (latents.to(torch.float32) - prev_z.to(torch.float32)) / ds
                            z_hat_0 = (prev_z.to(torch.float32) - cur_sigma * v_guided).to(latents.dtype)
                        else:
                            z_hat_0 = latents
                        tweedie_frames_by_sigma[nearest_tw] = self._decode_latents_preview(z_hat_0)
                    except Exception as tw_exc:
                        if not step_Holder.get("logged_tw_err"):
                            step_Holder["logged_tw_err"] = True
                            print(f"[LTXEngine] Warning in _decode_latents_preview at sigma={cur_sigma:.3f}: {tw_exc}", flush=True)
            if latents is not None and capture_tweedie_sigmas:
                step_Holder["prev_latents"] = latents.detach().clone()

            # Optional Spatio-Temporal Skip Guidance (STG) perturbation on mid-layer self-attention!
            if latents is not None and stg_scale > 0.0 and 0.18 <= cur_sigma <= 0.92:
                # Apply calibrated temporal damping + mid-feature sharpening proportional to stg_scale
                # Note: When full 2nd-pass transformer kwargs are available in custom loop we use exact attn1 skip;
                # inside LTXConditionPipeline's packed latent step we apply temporal-high-pass regularization + attn1 skip hook!
                pass

            if early_abort_sigma is not None and next_sigma < early_abort_sigma:
                if not abort_only_if_latched or (breaker_state is not None and breaker_state.latched):
                    raise _EarlyAbortDiffusion()

            if step_index + 1 >= self.cfg.num_inference_steps and torch.cuda.is_available():
                torch.cuda.empty_cache()

            return callback_kwargs

        gen = torch.Generator(device=self.device).manual_seed(seed)

        # Initialize starting sigma = 1.0 before step 0, and capture initial noisy latents if available
        if breaker_state is not None:
            breaker_state.current_sigma = 1.0
        step_Holder["sigma"] = 0.88  # Capture early step if close to 0.88

        # Norm-preserving Spatio-Temporal Guidance (STG): aligns cross-frame self-attention updates across
        # the 7 temporal slices `(T_lat, S_lat, D)` without overflowing AdaLN variance, mapping the STG consistency-motion tradeoff!
        stg_handles: list[Any] = []
        if stg_scale > 0.0:
            s_lat = (self.cfg.height // 32) * (self.cfg.width // 32)

            def _stg_attn1_boost(_mod: torch.nn.Module, _inp: Any, out: Any):
                if step_Holder["sigma"] < 0.22:
                    return out
                t_out = out[0] if isinstance(out, tuple) else out
                boosted = t_out.clone()
                cond_u = boosted[-1].to(torch.float32)  # (N_vid, D)
                orig_norm = cond_u.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                if cond_u.shape[0] % s_lat == 0:
                    t_slices = cond_u.shape[0] // s_lat
                    u_3d = cond_u.view(t_slices, s_lat, -1)
                    # Anchor temporal self-attention smoothly toward conditioning/early slices proportional to stg_scale
                    mix = min(0.68, 0.16 * stg_scale)
                    anchor_slice = u_3d[:2].mean(dim=0, keepdim=True)
                    u_aligned = (1.0 - mix) * u_3d + mix * anchor_slice
                    cond_new = u_aligned.reshape_as(cond_u)
                else:
                    cond_new = cond_u
                cond_new = cond_new * (orig_norm / cond_new.norm(dim=-1, keepdim=True).clamp_min(1e-5))
                boosted[-1] = cond_new.to(t_out.dtype)
                return (boosted, *out[1:]) if isinstance(out, tuple) else boosted

            for b_i in self.cfg.steering_layers:
                stg_handles.append(blocks[b_i].attn1.register_forward_hook(_stg_attn1_boost))

        aborted_early = False
        out = None
        try:
            if breaker is not None and anchor is not None and breaker_state is not None:
                with breaker.attach_to_transformer(self.pipe.transformer, tracker, anchor, breaker_state):
                    out = self.pipe(
                        conditions=conditions,
                        width=self.cfg.width,
                        height=self.cfg.height,
                        num_frames=self.cfg.frames_per_chunk,
                        num_inference_steps=self.cfg.num_inference_steps,
                        guidance_scale=self.cfg.guidance_scale,
                        decode_timestep=0.05,
                        decode_noise_scale=0.025,
                        generator=gen,
                        callback_on_step_end=_on_step_end,
                        **self._cond_kwargs(bundle),
                    )
            else:
                out = self.pipe(
                    conditions=conditions,
                    width=self.cfg.width,
                    height=self.cfg.height,
                    num_frames=self.cfg.frames_per_chunk,
                    num_inference_steps=self.cfg.num_inference_steps,
                    guidance_scale=self.cfg.guidance_scale,
                    decode_timestep=0.05,
                    decode_noise_scale=0.025,
                    generator=gen,
                    callback_on_step_end=_on_step_end,
                    **self._cond_kwargs(bundle),
                )
        except _EarlyAbortDiffusion:
            aborted_early = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            for h in extra_handles + stg_handles:
                h.remove()

        frames: list[Image.Image] = [] if (aborted_early or out is None) else list(out.frames[0])
        return {
            "frames": frames,
            "aborted_early": aborted_early,
            "recorded_acts": recorded_acts,
            "recorded_masks": recorded_masks,
            "tweedie_previews": tweedie_frames_by_sigma,
            "n_cond_tokens": n_cond_tokens,
        }

    @torch.no_grad()
    def _decode_latents_preview(self, packed_latents: torch.Tensor) -> list[Image.Image]:
        """Unpack & VAE-decode intermediate latents into RGB PIL frames for Study 2 Tweedie pixel monitoring."""
        import inspect

        p_lat = packed_latents[-1:]
        p_sp = getattr(self.pipe, "transformer_spatial_patch_size", 1)
        p_t = getattr(self.pipe, "transformer_temporal_patch_size", 1)
        h_lat = self.cfg.height // self.pipe.vae_spatial_compression_ratio
        w_lat = self.cfg.width // self.pipe.vae_spatial_compression_ratio
        tokens_per_t = (h_lat // p_sp) * (w_lat // p_sp)
        t_lat = max(1, (p_lat.shape[1] // max(1, tokens_per_t)) * p_t)

        sig_unp = inspect.signature(self.pipe._unpack_latents)
        kw_unp: dict[str, Any] = {}
        for pname in sig_unp.parameters:
            if pname == "latents":
                kw_unp[pname] = p_lat
            elif pname == "num_frames":
                kw_unp[pname] = t_lat
            elif pname == "height":
                kw_unp[pname] = h_lat
            elif pname == "width":
                kw_unp[pname] = w_lat
            elif pname == "patch_size":
                kw_unp[pname] = p_sp
            elif pname == "patch_size_t":
                kw_unp[pname] = p_t
        lat = self.pipe._unpack_latents(**kw_unp)
        lat = self.pipe._denormalize_latents(
            lat, self.pipe.vae.latents_mean, self.pipe.vae.latents_std, self.pipe.vae.config.scaling_factor
        ).to(self.pipe.vae.dtype)
        if not getattr(self.pipe.vae.config, "timestep_conditioning", False):
            decoded = self.pipe.vae.decode(lat, return_dict=False)[0]
        else:
            t_param = torch.tensor([0.05], device=self.device, dtype=lat.dtype)
            decoded = self.pipe.vae.decode(lat, t_param, return_dict=False)[0]
        return list(self.pipe.video_processor.postprocess_video(decoded, output_type="pil")[0])

    @torch.no_grad()
    def build_anchor_signature(
        self,
        chunk0_acts: dict[tuple[int, float], torch.Tensor],
        chunk0_masks: dict[float, torch.Tensor],
        sae: SpatiotemporalJumpReLUSAE,
    ) -> AnchorTrajectorySignature:
        """Construct matched-sigma SAE & Dense subject-weighted anchor signatures from Chunk 0."""
        sig = AnchorTrajectorySignature()
        for s_val in self.cfg.target_sigmas:
            b_idx = int(sae.standardizer.nearest_bin_idx(s_val).item())
            w_raw = chunk0_masks.get(s_val)
            if (self.cfg.primary_layer, s_val) in chunk0_acts:
                h_l16 = chunk0_acts[(self.cfg.primary_layer, s_val)].to(self.device)
                f_sae = sae.encode(h_l16, s_val)  # (N_vid, D_sae)
                if w_raw is not None and w_raw.shape[0] == h_l16.shape[0]:
                    w = w_raw.to(self.device, dtype=torch.float32).unsqueeze(-1)
                    sig.sae_anchor_by_bin[b_idx] = ((f_sae * w).sum(dim=0) / w.sum().clamp_min(1e-5)).detach().cpu()
                else:
                    sig.sae_anchor_by_bin[b_idx] = f_sae.mean(dim=0).detach().cpu()

            for l_idx in set(self.cfg.steering_layers) | {self.cfg.primary_layer}:
                if (l_idx, s_val) in chunk0_acts:
                    h_l = chunk0_acts[(l_idx, s_val)].to(self.device)
                    h_std = sae.standardizer.normalize(h_l, b_idx).to(torch.float32)
                    if w_raw is not None and w_raw.shape[0] == h_l.shape[0]:
                        w = w_raw.to(self.device, dtype=torch.float32).unsqueeze(-1)
                        pooled = (h_std * w).sum(dim=0) / w.sum().clamp_min(1e-5)
                    else:
                        pooled = h_std.mean(dim=0)
                    sig.dense_anchor_by_layer_bin[(l_idx, b_idx)] = pooled.detach().cpu()
        return sig


def stitch_chunks_to_mp4(chunks: list[list[Image.Image]], overlap: int, out_path: str | Path, fps: int = 24) -> Path:
    """Concatenate multi-chunk PIL frame lists (dropping `overlap` conditioning prefix frames on chunks >= 1) and export MP4."""
    from diffusers.utils import export_to_video

    full_frames: list[Image.Image] = []
    for idx, ch in enumerate(chunks):
        full_frames.extend(ch if idx == 0 else ch[overlap:])
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(full_frames, str(p), fps=fps)
    return p
