"""Per-Sigma Timestep Standardizer + 16,384-Latent JumpReLU Sparse Autoencoder with STE Thresholds.

Implements Critique 1 (removing Flow-Matching AdaLN noise-level shift before sparse coding) and
Rajamanoharan et al. (2024) JumpReLU training with Straight-Through Estimator (STE) gradients on
log-threshold `log_theta` plus unit-norm decoder projection and dead-latent revival.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepStandardizer(nn.Module):
    """Stores empirical per-sigma-bin `(mean, std)` vectors `(B_sigma, D)` so `h_tilde` has zero mean
    and unit per-channel variance across every denoising step `sigma_m`.
    """

    def __init__(self, sigma_bins: tuple[float, ...], hidden_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("sigma_bins", torch.tensor(sigma_bins, dtype=torch.float32))
        self.register_buffer("means", torch.zeros(len(sigma_bins), hidden_dim, dtype=torch.float32))
        self.register_buffer("stds", torch.ones(len(sigma_bins), hidden_dim, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def nearest_bin_idx(self, sigma: float | torch.Tensor) -> torch.Tensor:
        if not isinstance(sigma, torch.Tensor):
            sigma_t = torch.tensor([float(sigma)], device=self.sigma_bins.device, dtype=torch.float32)
        else:
            sigma_t = sigma.to(device=self.sigma_bins.device, dtype=torch.float32)
        diffs = torch.abs(sigma_t.unsqueeze(-1) - self.sigma_bins.unsqueeze(0))
        return torch.argmin(diffs, dim=-1)

    @torch.no_grad()
    def fit(self, activations: torch.Tensor, bin_indices: torch.Tensor) -> None:
        """Fit per-sigma-bin mean and std from `(N, D)` float32/bfloat16 activations and `(N,)` int64 bin indices."""
        acts_f32 = activations.to(torch.float32)
        for b in range(len(self.sigma_bins)):
            mask = bin_indices == b
            if int(mask.sum()) >= 16:
                sub = acts_f32[mask]
                self.means[b] = sub.mean(dim=0)
                self.stds[b] = sub.std(dim=0).clamp_min(self.eps)
        self.fitted.fill_(True)

    def normalize(self, h: torch.Tensor, bin_idx: int | torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        h_f = h.to(torch.float32)
        if isinstance(bin_idx, int):
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
        else:
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
            while mu.ndim < h_f.ndim:
                mu = mu.unsqueeze(1)
                sd = sd.unsqueeze(1)
        return ((h_f - mu) / (sd + self.eps)).to(orig_dtype)

    def denormalize(self, h_norm: torch.Tensor, bin_idx: int | torch.Tensor) -> torch.Tensor:
        orig_dtype = h_norm.dtype
        h_f = h_norm.to(torch.float32)
        if isinstance(bin_idx, int):
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
        else:
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
            while mu.ndim < h_f.ndim:
                mu = mu.unsqueeze(1)
                sd = sd.unsqueeze(1)
        return (h_f * (sd + self.eps) + mu).to(orig_dtype)


class _JumpReLUFunction(torch.autograd.Function):
    """JumpReLU(z, theta) = z * H(z - theta) with rectangular STE kernel of bandwidth `eps` for `theta`."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        theta = torch.exp(log_theta)
        active = (z > theta).to(z.dtype)
        ctx.save_for_backward(z, theta, active)
        ctx.bandwidth = bandwidth
        return z * active

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta, active = ctx.saved_tensors
        bw = ctx.bandwidth
        grad_z = grad_out * active
        in_window = (torch.abs(z - theta) <= (bw * 0.5)).to(z.dtype)
        # d/d(log_theta) [z * H(z - theta)] = -(theta / bw) * z * rect((z - theta)/bw)
        grad_log_theta = -(theta / bw) * (grad_out * z * in_window).sum(dim=0)
        return grad_z, grad_log_theta, None


class _HeavisideSTEFunction(torch.autograd.Function):
    """Differentiable L0 surrogate H(z - theta) whose gradient w.r.t. `(z, log_theta)` uses bandwidth `bw`."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        theta = torch.exp(log_theta)
        active = (z > theta).to(z.dtype)
        ctx.save_for_backward(z, theta)
        ctx.bandwidth = bandwidth
        return active

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta = ctx.saved_tensors
        bw = ctx.bandwidth
        in_window = (torch.abs(z - theta) <= (bw * 0.5)).to(z.dtype)
        rect = in_window / bw
        grad_z = grad_out * rect
        grad_log_theta = -(theta * (grad_out * rect).sum(dim=0))
        return grad_z, grad_log_theta, None


class SpatiotemporalJumpReLUSAE(nn.Module):
    """16,384-latent JumpReLU Sparse Autoencoder on standardized 3D Video DiT residual states."""

    def __init__(
        self,
        d_in: int = 2048,
        d_sae: int = 16384,
        init_threshold: float = 0.08,
        ste_bandwidth: float = 0.05,
        sigma_bins: tuple[float, ...] = (0.88, 0.75, 0.62, 0.48, 0.34, 0.20),
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.ste_bandwidth = ste_bandwidth

        self.standardizer = TimestepStandardizer(sigma_bins=sigma_bins, hidden_dim=d_in)
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=torch.float32))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae, dtype=torch.float32))
        self.b_enc = nn.Parameter(torch.zeros(d_sae, dtype=torch.float32))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in, dtype=torch.float32))
        self.log_theta = nn.Parameter(torch.full((d_sae,), math.log(init_threshold), dtype=torch.float32))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
            # Tied-transpose initialization avoids dead latents at step 0!
            self.W_enc.data.copy_(self.W_dec.data.T * 0.85)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    @torch.no_grad()
    def remove_parallel_decoder_grads_(self) -> None:
        if self.W_dec.grad is not None:
            proj = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True) * self.W_dec.data
            self.W_dec.grad.sub_(proj)

    def encode_standardized(self, h_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(f_sparse, pre_act_z)` on already-standardized float32 inputs `(..., D)`."""
        x = h_std.to(torch.float32) - self.b_dec
        z = F.relu(x @ self.W_enc + self.b_enc)
        orig_shape = z.shape
        z_flat = z.reshape(-1, self.d_sae)
        f_flat = _JumpReLUFunction.apply(z_flat, self.log_theta, self.ste_bandwidth)
        return f_flat.reshape(orig_shape), z

    def decode_standardized(self, f_sparse: torch.Tensor) -> torch.Tensor:
        return f_sparse.to(torch.float32) @ self.W_dec + self.b_dec

    def forward_standardized(self, h_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_hat, f_sparse, l0_per_token)` for JumpReLU training."""
        x = h_std.to(torch.float32) - self.b_dec
        z = F.relu(x @ self.W_enc + self.b_enc)
        f = _JumpReLUFunction.apply(z, self.log_theta, self.ste_bandwidth)
        active = _HeavisideSTEFunction.apply(z, self.log_theta, self.ste_bandwidth)
        h_hat = f @ self.W_dec + self.b_dec
        l0 = active.sum(dim=-1)
        return h_hat, f, l0

    @torch.no_grad()
    def encode(self, h_raw: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
        """Standardize `h_raw` at flow timestep `sigma` and return sparse latent activations `(..., d_sae)`."""
        b_idx = int(self.standardizer.nearest_bin_idx(sigma).item())
        h_std = self.standardizer.normalize(h_raw, b_idx)
        f_sparse, _ = self.encode_standardized(h_std)
        return f_sparse


@dataclass
class LatentAttributionResult:
    identity_latent_ids: list[int]
    drift_latent_ids: list[int]
    identity_persistence_scores: list[float]
    drift_cohens_d: list[float]
    mean_l0: float
    explained_variance_r2: float


@torch.no_grad()
def attribute_identity_vs_drift_latents(
    sae: SpatiotemporalJumpReLUSAE,
    chunk0_acts: torch.Tensor,
    drifted_acts: torch.Tensor,
    stable_acts: torch.Tensor,
    sigma: float,
    top_k_identity: int = 64,
    top_k_drift: int = 48,
    already_encoded_pools: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    token_sample_raw: torch.Tensor | None = None,
) -> LatentAttributionResult:
    """Rank all 16k SAE latents along two orthogonal mechanistic axes.
    Crucially, because JumpReLU is nonlinear (`JumpReLU(E[h]) != E[JumpReLU(h)]`), sparse encoding
    MUST happen on individual 3D spacetime tokens BEFORE pooling across spatial subject masks (`already_encoded_pools`),
    while `R^2` and `mean_l0` are evaluated on unpooled individual spacetime tokens (`token_sample_raw`).
    """
    if already_encoded_pools is not None:
        f_c0, f_dr, f_st = already_encoded_pools
    else:
        f_c0 = sae.encode(chunk0_acts, sigma)
        f_dr = sae.encode(drifted_acts, sigma)
        f_st = sae.encode(stable_acts, sigma)

    tok_ref = token_sample_raw if token_sample_raw is not None else chunk0_acts
    b_idx = int(sae.standardizer.nearest_bin_idx(sigma).item())
    h_std = sae.standardizer.normalize(tok_ref, b_idx).to(torch.float32)
    f_tok = sae.encode(tok_ref, sigma)
    h_hat = sae.decode_standardized(f_tok)
    total_var = ((h_std - h_std.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-8)
    resid_var = ((h_std - h_hat) ** 2).sum()
    r2 = float(1.0 - (resid_var / total_var).item())
    mean_l0 = float((f_tok > 0).to(torch.float32).sum(dim=-1).mean().item())

    # 1. Identity persistence on matched Chunk 0 vs Stable continuations
    n_pair = min(f_c0.shape[0], f_st.shape[0])
    a = f_c0[:n_pair]
    b = f_st[:n_pair]
    num = (a * b).sum(dim=0)
    den = (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-6)
    col_cos = num / den
    fire_rate = ((a > 0).to(torch.float32).mean(dim=0) + (b > 0).to(torch.float32).mean(dim=0)) * 0.5
    # Exclude overly ubiquitous background latents (>75% fire rate) so latents are entity-specific!
    selectivity = ((fire_rate >= 0.02) & (fire_rate <= 0.70)).to(torch.float32)
    persistence_score = col_cos * torch.sqrt(fire_rate.clamp_min(1e-6)) * selectivity

    # 2. Drift / Warble Cohen's d between drifted chunks vs (Chunk 0 + stable chunks)
    clean_pool = torch.cat([f_c0, f_st], dim=0)
    mu_dr = f_dr.mean(dim=0)
    mu_cl = clean_pool.mean(dim=0)
    var_pool = 0.5 * (f_dr.var(dim=0, unbiased=False) + clean_pool.var(dim=0, unbiased=False))
    cohens_d = (mu_dr - mu_cl) / torch.sqrt(var_pool + 1e-5)

    # Disjoint selection: top-K drift latents first, then top-K identity latents excluding drift set
    drift_vals, drift_idx = torch.topk(cohens_d, k=min(top_k_drift, sae.d_sae))
    masked_pers = persistence_score.clone()
    masked_pers[drift_idx] = -1e9
    id_vals, id_idx = torch.topk(masked_pers, k=min(top_k_identity, sae.d_sae))

    return LatentAttributionResult(
        identity_latent_ids=[int(i) for i in id_idx.tolist()],
        drift_latent_ids=[int(i) for i in drift_idx.tolist()],
        identity_persistence_scores=[round(float(v), 4) for v in id_vals.tolist()],
        drift_cohens_d=[round(float(v), 4) for v in drift_vals.tolist()],
        mean_l0=round(mean_l0, 2),
        explained_variance_r2=round(r2, 4),
    )
