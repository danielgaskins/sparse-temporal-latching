"""Surgical 3D Video DiT forward hooks for LTX-Video:
1. T5 Cross-Attention Subject Noun Spatial Mask (`w_{f,h,w} in [0, 1]`),
2. Matched-Sigma Multi-Layer Residual Stream Activation Cacher,
3. Spatio-Temporal Skip Guidance (STG, Hyung et al.) Self-Attention Skip Context,
4. Closed-Loop Subject-Routed SAE & Dense Temporal Circuit Breaker.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from .jumprelu_sae import SpatiotemporalJumpReLUSAE


def find_subject_token_indices(tokenizer: Any, prompt: str, subject_phrase: str, max_seq_len: int = 128) -> list[int]:
    """Locate the token span of `subject_phrase` inside `prompt` for T5 cross-attention routing."""
    full_ids = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_seq_len,
        truncation=True,
        return_tensors="pt",
    ).input_ids[0].tolist()
    subj_ids = tokenizer(subject_phrase, add_special_tokens=False).input_ids
    # Filter out trivial determiners ("a", "an", "the") at start of subject_phrase so mask focuses on content nouns!
    if len(subj_ids) > 2:
        first_tok = tokenizer.decode([subj_ids[0]]).strip().lower()
        if first_tok in ("a", "an", "the"):
            subj_ids = subj_ids[1:]
    if not subj_ids:
        return [0, 1]

    # Subsequence match
    m = len(subj_ids)
    for i in range(len(full_ids) - m + 1):
        if full_ids[i : i + m] == subj_ids:
            return list(range(i, i + m))

    # Fallback: set intersection of content token IDs inside non-padding prefix
    pad_id = getattr(tokenizer, "pad_token_id", 0)
    subj_set = set(subj_ids)
    matched = [idx for idx, tid in enumerate(full_ids) if tid != pad_id and tid in subj_set]
    return matched if matched else [0, 1, 2]


class CrossAttentionSubjectTracker:
    """Computes zero-overhead spatial subject probability mask `w_vid in [0, 1]^(N_vid,)` from `block.attn2` Q/K."""

    def __init__(self, subject_token_indices: list[int], num_heads: int = 32, head_dim: int = 64) -> None:
        self.subject_token_indices = subject_token_indices
        self.num_heads = num_heads
        self.head_dim = head_dim
        self._last_q: torch.Tensor | None = None
        self.latest_mask: torch.Tensor | None = None  # Shape: (N_vid,) float32 in [0, 1]

    def attach(self, attn2_module: nn.Module) -> list[Any]:
        handles = []

        def _q_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            # Conditional stream is last element along batch dim (handles B=2 CFG `[uncond, cond]` and B=1)
            self._last_q = out[-1:].detach()

        def _k_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            if self._last_q is None:
                return
            q = self._last_q  # (1, N_vid, H*D)
            k = out[-1:].detach()  # (1, N_txt, H*D)
            n_vid = q.shape[1]
            n_txt = k.shape[1]
            valid_idx = [i for i in self.subject_token_indices if 0 <= i < n_txt]
            if not valid_idx:
                valid_idx = [0]
            qh = q.view(1, n_vid, self.num_heads, self.head_dim).transpose(1, 2).to(torch.float32)  # (1, H, N_vid, D)
            kh = k.view(1, n_txt, self.num_heads, self.head_dim).transpose(1, 2).to(torch.float32)  # (1, H, N_txt, D)
            scale = 1.0 / math.sqrt(self.head_dim)
            # Compute logits across active text tokens (N_txt <= 128 -> tiny & exact softmax!)
            logits = torch.matmul(qh, kh.transpose(-2, -1)) * scale  # (1, H, N_vid, N_txt)
            probs = torch.softmax(logits, dim=-1)
            subj_mass = probs[:, :, :, valid_idx].sum(dim=-1).mean(dim=1).squeeze(0)  # (N_vid,)
            # Robust min-max percentile normalization into [0.05, 1.0] so subject peak = 1.0 and background ~ 0.05
            lo = torch.quantile(subj_mass, 0.20)
            hi = torch.quantile(subj_mass, 0.95).clamp_min(lo + 1e-5)
            norm_mask = ((subj_mass - lo) / (hi - lo)).clamp(0.0, 1.0)
            self.latest_mask = norm_mask

        handles.append(attn2_module.to_q.register_forward_hook(_q_hook))
        handles.append(attn2_module.to_k.register_forward_hook(_k_hook))
        return handles


@contextmanager
def stg_skip_self_attention(transformer: nn.Module, skip_layers: tuple[int, ...] = (12, 14, 16, 18)):
    """Spatio-Temporal Skip Guidance (Hyung et al., CVPR 2025): zeroes the `attn1` self-attention update
    on designated mid-network blocks during the auxiliary STG forward pass.
    """
    handles = []

    def _zero_out_hook(_mod: nn.Module, _inp: Any, out: Any):
        if isinstance(out, torch.Tensor):
            return torch.zeros_like(out)
        if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
            return (torch.zeros_like(out[0]), *out[1:])
        return out

    try:
        blocks = getattr(transformer, "transformer_blocks")
        for idx in skip_layers:
            if 0 <= idx < len(blocks):
                handles.append(blocks[idx].attn1.register_forward_hook(_zero_out_hook))
        yield
    finally:
        for h in handles:
            h.remove()


@dataclass
class AnchorTrajectorySignature:
    """Stores Chunk 0's per-sigma-bin subject-weighted anchor representations for matched-sigma gating & steering."""

    # Mapping `bin_idx -> (d_sae,)` subject-weighted sparse identity vector from Chunk 0
    sae_anchor_by_bin: dict[int, torch.Tensor] = field(default_factory=dict)
    # Mapping `(layer_idx, bin_idx) -> (d_model,)` normalized subject residual mean from Chunk 0
    dense_anchor_by_layer_bin: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)


@dataclass
class ClosedLoopBreakerState:
    mode: str  # "unsteered", "always_dense", "closed_dense", "closed_sae"
    threshold_tau: float = 0.25
    alpha_id: float = 0.18       # Contractive restoration gain per planning block toward Chunk-0 sparse projection c_0
    beta_drift: float = 0.10     # Contractive orthogonal damping per planning block on 48 universal drift/warble latents
    dense_step_gain: float = 0.065  # Per-block additive gain for dense baselines across 4 blocks x 12 steps
    mask_floor_w0: float = 0.72  # 0.72 = Smooth Ramp (shear-free), 0.08 = Sharp Silhouette (character identity)
    gate_sigma: float = 0.75
    dual_gate_sigmas: tuple[float, ...] = ()  # Optional multi-step early-abort SAE scoring e.g. (0.75, 0.62)
    min_steer_sigma: float = 0.24   # Steer across structural + mid-refinement steps sigma in [0.86, 0.24]
    n_cond_tokens: int = 0  # Conditioning overlap tokens at start of sequence (never steered!)
    current_sigma: float = 1.0
    enabled_pass: bool = True  # False during auxiliary STG skip passes
    monitor_only: bool = False  # Record gate scores & latch flag without modifying residual/attn1 activations

    # Telemetry populated during trajectory execution
    gate_checked: bool = False
    latched: bool = False
    peak_drift_score: float = 0.0
    gate_scores_by_sigma: dict[float, float] = field(default_factory=dict)
    warble_by_sigma: dict[float, float] = field(default_factory=dict)


class ClosedLoopTemporalCircuitBreaker:
    """Subject-Routed Matched-Sigma Circuit Breaker across planning blocks `L = {12, 14, 16, 18}`."""

    def __init__(
        self,
        *,
        sae: SpatiotemporalJumpReLUSAE,
        identity_latent_ids: list[int],
        drift_latent_ids: list[int],
        primary_layer: int = 16,
        steering_layers: tuple[int, ...] = (12, 14, 16, 18),
    ) -> None:
        self.sae = sae
        self.identity_ids = torch.tensor(identity_latent_ids, dtype=torch.long)
        self.drift_ids = torch.tensor(drift_latent_ids, dtype=torch.long)
        self.primary_layer = primary_layer
        self.steering_layers = steering_layers

    def compute_sae_drift_distance(
        self,
        h_cond: torch.Tensor,
        sigma: float,
        subject_mask: torch.Tensor | None,
        anchor: AnchorTrajectorySignature,
        n_cond_tokens: int = 0,
    ) -> tuple[float, torch.Tensor]:
        """Compute matched-sigma cosine drift distance on generated tokens weighted by `subject_mask`."""
        b_idx = int(self.sae.standardizer.nearest_bin_idx(sigma).item())
        h_gen = h_cond[n_cond_tokens:]  # (N_gen, D)
        f_gen = self.sae.encode(h_gen, sigma)  # (N_gen, D_sae)

        if subject_mask is not None and subject_mask.shape[0] == h_cond.shape[0]:
            w = subject_mask[n_cond_tokens:].to(f_gen.device, dtype=torch.float32).unsqueeze(-1)
            w_sum = w.sum().clamp_min(1e-5)
            f_pool = (f_gen * w).sum(dim=0) / w_sum
        else:
            f_pool = f_gen.mean(dim=0)

        ref_full = anchor.sae_anchor_by_bin.get(b_idx)
        if ref_full is None:
            return 0.0, f_pool
        ref_dev = ref_full.to(f_pool.device, dtype=torch.float32)
        dr_idx = self.drift_ids.to(f_pool.device)
        ref_clean = ref_dev.clone()
        if dr_idx.numel() > 0:
            ref_clean[dr_idx] = 0.0

        # Instance-indexed sparse anchor support: select THIS clip's Top-K active Chunk-0 subject latents!
        k_sel = min(max(1, int(self.identity_ids.numel())), ref_clean.shape[0])
        _, clip_id_idx = torch.topk(ref_clean, k=k_sel)
        cur_id = f_pool[clip_id_idx]
        ref_id = ref_clean[clip_id_idx]
        if float(cur_id.norm().item()) < 1e-5 and float(ref_id.norm().item()) < 1e-5:
            return 0.0, f_pool
        cos_sim = F.cosine_similarity(cur_id.unsqueeze(0), ref_id.unsqueeze(0), dim=-1).item()
        id_decay = max(0.0, 1.0 - cos_sim)
        dr_surge = 0.0
        dr_abs = 0.0
        if dr_idx.numel() > 0:
            dr_mean_cur = float(f_pool[dr_idx].mean().item())
            dr_surge = max(0.0, dr_mean_cur - float(ref_dev[dr_idx].mean().item()))
            if id_decay > 1e-4:
                dr_abs = dr_mean_cur
        drift_dist = float(0.35 * id_decay + 5.0 * dr_surge + 4.0 * dr_abs)
        return drift_dist, f_pool

    def compute_dense_drift_distance(
        self,
        h_cond: torch.Tensor,
        sigma: float,
        subject_mask: torch.Tensor | None,
        anchor: AnchorTrajectorySignature,
        n_cond_tokens: int = 0,
    ) -> float:
        b_idx = int(self.sae.standardizer.nearest_bin_idx(sigma).item())
        ref = anchor.dense_anchor_by_layer_bin.get((self.primary_layer, b_idx))
        if ref is None:
            return 0.0
        h_gen = self.sae.standardizer.normalize(h_cond[n_cond_tokens:], b_idx).to(torch.float32)
        if subject_mask is not None and subject_mask.shape[0] == h_cond.shape[0]:
            w = subject_mask[n_cond_tokens:].to(h_gen.device, dtype=torch.float32).unsqueeze(-1)
            cur = (h_gen * w).sum(dim=0) / w.sum().clamp_min(1e-5)
        else:
            cur = h_gen.mean(dim=0)
        cos_sim = F.cosine_similarity(cur.unsqueeze(0), ref.to(cur.device).unsqueeze(0), dim=-1).item()
        return float(max(0.0, 1.0 - cos_sim))

    @contextmanager
    def attach_to_transformer(
        self,
        transformer: nn.Module,
        tracker: CrossAttentionSubjectTracker,
        anchor: AnchorTrajectorySignature,
        state: ClosedLoopBreakerState,
    ):
        """Attach closed-loop gating & subject-routed steering hooks to `transformer.transformer_blocks`."""
        blocks = getattr(transformer, "transformer_blocks")
        handles = list(tracker.attach(blocks[self.primary_layer].attn2))

        # Precompute unit-norm SAE decoder subspaces on device
        device = next(self.sae.parameters()).device
        id_dec = F.normalize(self.sae.W_dec[self.identity_ids.to(device)].detach(), dim=-1)  # (K_id, D)
        dr_dec = F.normalize(self.sae.W_dec[self.drift_ids.to(device)].detach(), dim=-1)     # (K_dr, D)
        # Orthonormalize drift dictionary via QR so projection removes drift cleanly without double-counting!
        q_drift, _ = torch.linalg.qr(dr_dec.T)  # (D, K_dr)

        def _make_block_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any):
                if not state.enabled_pass or state.mode == "unsteered":
                    return out
                sigma = state.current_sigma
                if sigma < state.min_steer_sigma:
                    return out

                h_tensor = out[0] if isinstance(out, tuple) else out
                # Conditional slice is last batch item (`[-1]`)
                h_cond = h_tensor[-1]  # (N_vid, D)
                n_cond = state.n_cond_tokens
                if h_cond.shape[0] <= n_cond:
                    return out

                b_idx = int(self.sae.standardizer.nearest_bin_idx(sigma).item())

                # Evaluate gate on primary_layer strictly at matched structural gate step(s)
                if layer_idx == self.primary_layer:
                    if state.mode == "always_dense":
                        state.latched = True
                    elif state.dual_gate_sigmas:
                        nearest_gs = min(state.dual_gate_sigmas, key=lambda g: abs(sigma - g))
                        if abs(sigma - nearest_gs) <= 0.045 and nearest_gs not in state.gate_scores_by_sigma:
                            if state.mode == "closed_sae":
                                d_val, f_p = self.compute_sae_drift_distance(
                                    h_cond, sigma, tracker.latest_mask, anchor, n_cond_tokens=n_cond
                                )
                                if self.drift_ids.numel() > 0:
                                    state.warble_by_sigma[nearest_gs] = round(
                                        float(f_p[self.drift_ids.to(f_p.device)].mean().item()), 5
                                    )
                            else:
                                d_val = self.compute_dense_drift_distance(
                                    h_cond, sigma, tracker.latest_mask, anchor, n_cond_tokens=n_cond
                                )
                            state.gate_scores_by_sigma[nearest_gs] = round(d_val, 5)
                            if nearest_gs <= state.gate_sigma + 0.02:
                                if d_val > state.peak_drift_score:
                                    state.peak_drift_score = d_val
                                if d_val > state.threshold_tau:
                                    state.latched = True
                    elif not state.gate_checked and abs(sigma - state.gate_sigma) <= 0.045:
                        state.gate_checked = True
                        if state.mode == "closed_sae":
                            d_val, f_p = self.compute_sae_drift_distance(
                                h_cond, sigma, tracker.latest_mask, anchor, n_cond_tokens=n_cond
                            )
                            if self.drift_ids.numel() > 0:
                                state.warble_by_sigma[round(float(sigma), 3)] = round(
                                    float(f_p[self.drift_ids.to(f_p.device)].mean().item()), 5
                                )
                        else:
                            d_val = self.compute_dense_drift_distance(
                                h_cond, sigma, tracker.latest_mask, anchor, n_cond_tokens=n_cond
                            )
                        state.gate_scores_by_sigma[round(float(sigma), 3)] = round(d_val, 5)
                        if d_val > state.peak_drift_score:
                            state.peak_drift_score = d_val
                        if d_val > state.threshold_tau:
                            state.latched = True

                if state.monitor_only or not state.latched or layer_idx not in self.steering_layers:
                    return out

                # Subject spatial routing mask `w in [0, 1]^(N_gen, 1)` so background & conditioning frames stay untouched!
                h_gen = h_cond[n_cond:].to(torch.float32)  # (N_gen, D)
                if tracker.latest_mask is not None and tracker.latest_mask.shape[0] == h_cond.shape[0]:
                    w = tracker.latest_mask[n_cond:].to(h_gen.device, dtype=torch.float32).unsqueeze(-1)
                else:
                    w = torch.ones((h_gen.shape[0], 1), device=h_gen.device, dtype=torch.float32)

                token_norms = h_gen.norm(dim=-1, keepdim=True).clamp_min(1e-5)

                if state.mode == "closed_sae":
                    # Per-token universal 48-latent warble/drift suppression (`D`) via TimestepStandardizer,
                    # paired with smooth shear-free subject-routed `attn1` coherence below!
                    h_std = self.sae.standardizer.normalize(h_gen, b_idx).to(torch.float32)
                    std_norms = h_std.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                    f_tok, _ = self.sae.encode_standardized(h_std)  # (N_gen, 16384)
                    dr_dev = self.drift_ids.to(h_gen.device)
                    if dr_dev.numel() > 0:
                        dr_dec_sub = F.normalize(self.sae.W_dec[dr_dev].detach().to(h_gen.device), dim=-1)
                        drift_vec = f_tok[:, dr_dev] @ dr_dec_sub
                    else:
                        drift_vec = torch.zeros_like(h_std)
                    dr_norm = drift_vec.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                    drift_bounded = drift_vec * torch.clamp((0.15 * std_norms) / dr_norm, max=1.0)
                    h_std_steered = h_std - (0.015 * w) * drift_bounded
                    h_std_steered = h_std_steered * (std_norms / h_std_steered.norm(dim=-1, keepdim=True).clamp_min(1e-5))
                    h_steered = self.sae.standardizer.denormalize(h_std_steered, b_idx).to(torch.float32)
                else:
                    # Dense steering baseline (Always-On Dense or Closed-Loop Dense): per-step gain scaled for multi-step ODE
                    ref_dense = anchor.dense_anchor_by_layer_bin.get((layer_idx, b_idx))
                    if ref_dense is None:
                        return out
                    ref_raw = self.sae.standardizer.denormalize(ref_dense.to(h_gen.device).unsqueeze(0), b_idx).to(torch.float32)
                    v_diff = F.normalize(ref_raw - h_gen.mean(dim=0, keepdim=True), dim=-1)
                    w_eff = torch.ones_like(w) if state.mode == "always_dense" else w
                    h_steered = h_gen + (state.dense_step_gain * w_eff * token_norms) * v_diff

                # Norm-preserving rescale so AdaLN downstream statistics never blow up!
                h_steered = h_steered * (token_norms / h_steered.norm(dim=-1, keepdim=True).clamp_min(1e-5))

                h_out = h_tensor.clone()
                h_out[-1, n_cond:] = h_steered.to(h_tensor.dtype)
                if isinstance(out, tuple):
                    return (h_out, *out[1:])
                return h_out

            return _hook

        def _make_subject_attn1_hook():
            def _attn1_hook(_mod: nn.Module, _inp: Any, out: Any):
                if (
                    not state.enabled_pass
                    or state.monitor_only
                    or state.mode != "closed_sae"
                    or not state.latched
                    or state.current_sigma < state.min_steer_sigma
                    or state.current_sigma > 0.90
                ):
                    return out
                t_out = out[0] if isinstance(out, tuple) else out
                cond_u = t_out[-1].to(torch.float32)  # (N_vid, D)
                n_cond = state.n_cond_tokens
                # LTX 49-frame chunks have 7 temporal slices (`1 + 48/8 = 7`), or `N_vid % n_cond == 0` in arbitrary-grid unit tests
                if cond_u.shape[0] >= 7 and cond_u.shape[0] % 7 == 0:
                    s_lat = cond_u.shape[0] // 7
                elif n_cond > 0 and cond_u.shape[0] % n_cond == 0:
                    s_lat = n_cond
                else:
                    s_lat = 0
                if s_lat <= 0:
                    return out
                t_slices = cond_u.shape[0] // s_lat
                if t_slices < 2:
                    return out
                n_cond_slices = max(1, min(t_slices - 1, n_cond // s_lat)) if n_cond > 0 else 1
                orig_norm = cond_u.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                u_3d = cond_u.view(t_slices, s_lat, -1)
                if tracker.latest_mask is not None and tracker.latest_mask.shape[0] == cond_u.shape[0]:
                    w_3d = tracker.latest_mask.to(cond_u.device, dtype=torch.float32).view(t_slices, s_lat, 1)
                    # Spatial profile `w_subj(w) = w_0 + (1 - w_0)*w`: Smooth Ramp (0.72) vs Sharp Mask (0.08)
                    w0 = float(state.mask_floor_w0)
                    w_subj = w0 + (1.0 - w0) * w_3d.clamp(0.0, 1.0)
                else:
                    w_subj = torch.full((t_slices, s_lat, 1), 0.85, device=cond_u.device, dtype=torch.float32)
                mix = 0.24 * w_subj
                mix[:n_cond_slices] = mix[:n_cond_slices] * 0.45  # Smooth transition across conditioning seam (no frame-9 step!)
                anchor_slice = u_3d[:2].mean(dim=0, keepdim=True)
                u_aligned = (1.0 - mix) * u_3d + mix * anchor_slice
                cond_new = u_aligned.reshape_as(cond_u)
                cond_new = cond_new * (orig_norm / cond_new.norm(dim=-1, keepdim=True).clamp_min(1e-5))
                boosted = t_out.clone()
                boosted[-1] = cond_new.to(t_out.dtype)
                return (boosted, *out[1:]) if isinstance(out, tuple) else boosted

            return _attn1_hook

        try:
            target_set = set(self.steering_layers) | {self.primary_layer}
            for l_idx in sorted(target_set):
                if 0 <= l_idx < len(blocks):
                    handles.append(blocks[l_idx].register_forward_hook(_make_block_hook(l_idx)))
                    if l_idx in self.steering_layers:
                        handles.append(blocks[l_idx].attn1.register_forward_hook(_make_subject_attn1_hook()))
            yield
        finally:
            for h in handles:
                h.remove()
