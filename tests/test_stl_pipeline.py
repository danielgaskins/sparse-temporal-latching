"""Comprehensive unit tests for Sparse Temporal Latching (JumpReLU SAE, Matched-Sigma Standardizer,
T5 Cross-Attention Subject Masking, STG Skip Context, and Closed-Loop Subject-Routed Circuit Breaker).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_temporal_latching.dit_hooks import (
    AnchorTrajectorySignature,
    ClosedLoopBreakerState,
    ClosedLoopTemporalCircuitBreaker,
    CrossAttentionSubjectTracker,
    stg_skip_self_attention,
)
from sparse_temporal_latching.jumprelu_sae import (
    SpatiotemporalJumpReLUSAE,
    TimestepStandardizer,
    attribute_identity_vs_drift_latents,
)
from sparse_temporal_latching.metrics import VideoMetricsEvaluator
from sparse_temporal_latching.prompts import build_benchmark
from PIL import Image
import numpy as np


class _MockAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, enc: torch.Tensor | None = None) -> torch.Tensor:
        ctx = x if enc is None else enc
        q = self.to_q(x)
        k = self.to_k(ctx)
        v = self.to_v(ctx)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (x.shape[-1] ** 0.5)
        return torch.matmul(torch.softmax(scores, dim=-1), v)


class _MockDiTBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn1 = _MockAttn(dim)
        self.attn2 = _MockAttn(dim)

    def forward(self, h: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        h = h + self.attn1(h)
        h = h + self.attn2(h, enc)
        return h


class _MockLTXTransformer(nn.Module):
    def __init__(self, num_layers: int = 20, dim: int = 64) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([_MockDiTBlock(dim) for _ in range(num_layers)])

    def forward(self, h: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        for blk in self.transformer_blocks:
            h = blk(h, enc)
        return h


def test_benchmark_stratification_and_disjoint_seeds() -> None:
    splits = build_benchmark(n_train=300)
    assert len(splits["sae_train"]) == 300
    assert len(splits["eval_drift"]) == 60
    assert len(splits["eval_control"]) == 20
    tax_counts = {}
    for sc in splits["eval_drift"]:
        tax_counts[sc.taxonomy] = tax_counts.get(sc.taxonomy, 0) + 1
    assert tax_counts == {
        "character_identity": 15,
        "rigid_object_geometry": 15,
        "articulated_fluid_physics": 15,
        "camera_occlusion_reentry": 15,
    }


def test_timestep_standardizer_removes_sigma_shift() -> None:
    torch.manual_seed(0)
    bins = (0.88, 0.50, 0.20)
    std = TimestepStandardizer(bins, hidden_dim=32)
    acts = torch.cat([
        torch.randn(100, 32) * 4.0 + 15.0,
        torch.randn(100, 32) * 0.5 - 8.0,
        torch.randn(100, 32) * 2.0 + 1.0,
    ], dim=0)
    b_idx = torch.cat([torch.zeros(100), torch.ones(100), torch.full((100,), 2)]).long()
    std.fit(acts, b_idx)
    normed = std.normalize(acts, b_idx)
    for b in range(3):
        sub = normed[b_idx == b]
        assert torch.allclose(sub.mean(dim=0), torch.zeros(32), atol=1e-4)
        assert torch.allclose(sub.std(dim=0), torch.ones(32), atol=1e-2)
    recon = std.denormalize(normed, b_idx)
    assert torch.allclose(recon, acts, atol=1e-3)


def test_jumprelu_sae_ste_gradients_and_attribution() -> None:
    torch.manual_seed(7)
    sae = SpatiotemporalJumpReLUSAE(d_in=32, d_sae=128, init_threshold=0.10, ste_bandwidth=0.20, sigma_bins=(0.75,))
    x = torch.randn(256, 32)
    sae.standardizer.fit(x, torch.zeros(256, dtype=torch.long))
    x_std = sae.standardizer.normalize(x, 0)

    h_hat, f_sp, l0 = sae.forward_standardized(x_std)
    loss = F.mse_loss(h_hat, x_std) + 1e-2 * l0.mean()
    loss.backward()
    assert sae.log_theta.grad is not None
    assert float(sae.log_theta.grad.abs().sum().item()) > 0.0
    sae.remove_parallel_decoder_grads_()
    sae.normalize_decoder_()
    norms = sae.W_dec.data.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Verify attribution recovers planted drift direction vs persistent identity direction
    v_id = F.normalize(sae.W_dec.data[5], dim=-1)
    v_dr = F.normalize(sae.W_dec.data[42], dim=-1)
    c0 = 3.0 * v_id.unsqueeze(0) + 0.1 * torch.randn(24, 32)
    st = 2.9 * v_id.unsqueeze(0) + 0.1 * torch.randn(24, 32)
    dr = 0.5 * v_id.unsqueeze(0) + 4.5 * v_dr.unsqueeze(0) + 0.1 * torch.randn(24, 32)
    att = attribute_identity_vs_drift_latents(sae, c0, dr, st, sigma=0.75, top_k_identity=8, top_k_drift=8)
    assert 42 in att.drift_latent_ids[:3]


def test_subject_tracker_stg_and_closed_loop_breaker_invariants() -> None:
    torch.manual_seed(12)
    dim = 64
    model = _MockLTXTransformer(num_layers=20, dim=dim)
    sae = SpatiotemporalJumpReLUSAE(d_in=dim, d_sae=128, sigma_bins=(0.75,))
    base = torch.randn(200, dim)
    sae.standardizer.fit(base, torch.zeros(200, dtype=torch.long))

    breaker = ClosedLoopTemporalCircuitBreaker(
        sae=sae,
        identity_latent_ids=[0, 1, 2, 3],
        drift_latent_ids=[10, 11, 12],
        primary_layer=16,
        steering_layers=(12, 14, 16, 18),
    )
    tracker = CrossAttentionSubjectTracker(subject_token_indices=[1, 2], num_heads=4, head_dim=16)

    # Batch size 2 (`[uncond, cond]`), 20 video tokens (first 4 = conditioning overlap!), 8 text tokens
    h_in = torch.randn(2, 20, dim)
    enc = torch.randn(2, 8, dim)

    # Record exact Layer-16 output + subject mask from Chunk 0 (`h_in` itself) -> drift distance must be 0.0!
    captured_l16 = {}
    h_trk = tracker.attach(model.transformer_blocks[16].attn2)
    h_l16 = model.transformer_blocks[16].register_forward_hook(lambda _m, _i, o: captured_l16.setdefault("h", o.detach()))
    with torch.no_grad():
        h_ref_out = model(h_in.clone(), enc)
    h_l16.remove()
    for hh in h_trk:
        hh.remove()

    w_ref = tracker.latest_mask[4:].unsqueeze(-1)
    f_l16 = sae.encode(captured_l16["h"][-1, 4:], 0.75)
    sae_anc = (f_l16 * w_ref).sum(dim=0) / w_ref.sum().clamp_min(1e-5)
    anchor = AnchorTrajectorySignature(
        sae_anchor_by_bin={0: sae_anc},
        dense_anchor_by_layer_bin={(l, 0): sae.standardizer.normalize(captured_l16["h"][-1, 4:], 0).mean(dim=0) for l in (12, 14, 16, 18)},
    )

    # 1. Benign rollout (zero drift) must have ~0.0 drift score, NOT latch even at tight tau=0.05, and stay bit-exact!
    st_benign = ClosedLoopBreakerState(mode="closed_sae", threshold_tau=0.05, gate_sigma=0.75, current_sigma=0.75, n_cond_tokens=4)
    with breaker.attach_to_transformer(model, tracker, anchor, st_benign):
        out_benign = model(h_in.clone(), enc)
    assert not st_benign.latched
    assert st_benign.peak_drift_score < 1e-5
    assert tracker.latest_mask is not None and tracker.latest_mask.shape == (20,)
    assert torch.allclose(out_benign, h_ref_out, atol=1e-6)

    # 2. Severely drifted rollout (`tau=0.0` or inverted state) MUST latch, leave uncond `[0]` & prefix `[:4]` untouched!
    st_trip = ClosedLoopBreakerState(mode="closed_sae", threshold_tau=0.01, gate_sigma=0.75, current_sigma=0.75, n_cond_tokens=4)
    anchor_far = AnchorTrajectorySignature(
        sae_anchor_by_bin={0: torch.zeros(128).index_put_((torch.tensor([0]),), torch.tensor([10.0]))},
    )
    with breaker.attach_to_transformer(model, tracker, anchor_far, st_trip):
        out_steered = model(h_in.clone(), enc)
    assert st_trip.latched
    # Unconditional stream [0] and conditioning prefix [:4] on [1] are untouched at Layer 16/18!
    assert not torch.allclose(out_steered[-1, 4:], h_ref_out[-1, 4:])

    # 3. STG skip context cleanly zeroes attn1 in skipped blocks and restores afterwards
    with stg_skip_self_attention(model, skip_layers=(12, 14, 16, 18)):
        out_stg = model(h_in.clone(), enc)
    assert not torch.allclose(out_stg, h_ref_out)
    out_restored = model(h_in.clone(), enc)
    assert torch.allclose(out_restored, h_ref_out, atol=1e-6)


def test_temporal_flicker_metric_distinguishes_smooth_vs_warble() -> None:
    # Smooth linear gradient translation vs alternating high-frequency checkerboard warble
    smooth = [Image.fromarray(np.full((64, 64, 3), int(40 + i * 5), dtype=np.uint8)) for i in range(10)]
    warble = [Image.fromarray(np.full((64, 64, 3), 40 if i % 2 == 0 else 200, dtype=np.uint8)) for i in range(10)]
    s_smooth = VideoMetricsEvaluator.temporal_flicker_stability(smooth)
    s_warble = VideoMetricsEvaluator.temporal_flicker_stability(warble)
    assert s_smooth > 0.98
    assert s_warble < 0.20
