# Sparse Temporal Latching: Subject-Routed SAE Circuit Breakers for Long-Horizon Video Diffusion

Mechanistic interpretability and closed-loop temporal control suite for **3D Video Diffusion Transformers (`Lightricks/LTX-Video`, 28 layers, `d = 2048`)**. Extends the **57.1% Depth JumpReLU Sparse Autoencoder + Closed-Loop Probe-Gated Circuit Breaker** framework from autoregressive LLM tool agents (`agentic-sabotage`) to **spatiotemporal video world models**.

## Core Architecture & Three-Study Suite

1. **Study 1 — Spatiotemporal SAE Anatomy at `57.1%` Depth (`Layer 16/28`):**
   - Per-timestep ($\sigma_m$) standardized residual caching across `{4, 8, 12, 16, 20, 24, 27}` removing AdaLN noise-schedule confounding.
   - `16,384`-latent (`8×` expansion) **JumpReLU Sparse Autoencoder** trained with Straight-Through Estimator (STE) thresholds on `2.02M` 3D spacetime tokens (`300` diverse rollouts × `6` denoising steps), disentangling **Subject-Persistent Identity Latents** from **High-Frequency Warble / Morphing Drift Latents**.
2. **Study 2 — Non-Tautological "Silent Drift" Across Denoising Steps & Chunk Boundaries:**
   - **Intra-Chunk Lead Time:** Compares the Matched-$\sigma$ Layer-16 SAE Drift Probe head-to-head against **DINOv2 Subject Similarity** evaluated on decoded single-step **Tweedie clean previews** $\text{VAE}(\hat{z}_0^{(\sigma_m)})$ at the *exact same* denoising step $\sigma_m$.
   - **Inter-Chunk Silent Commitment ("Chunk Boundary Re-Locking"):** Tests whether Layer-16 SAE drift latents in Chunk $c$ predict catastrophic identity/physics collapse in Chunk $c+1$ even when Chunk $c$'s rendered pixels still pass a black-box DINOv2 monitor.
3. **Study 3 — Closed-Loop Subject-Routed SAE Temporal Circuit Breaker:**
   - Uses zero-overhead **T5 Cross-Attention Subject Noun Routing** ($w_{f,h,w} \in [0, 1]$) so spatial background patches and foreground velocity/pose remain unperturbed.
   - Evaluates a **5-way Consistency vs. Motion Pareto Frontier** (*Unsteered `Extend`*, *Spatio-Temporal Skip Guidance [STG] Sweep*, *Always-On Dense Steering*, *Closed-Loop Dense Breaker*, and *Closed-Loop Subject-Routed 16k SAE Breaker*) across `60` 4-chunk trajectories (`4` drift taxonomies) + `20` low-drift benign controls (`0.0%` false-trigger rate verification).

## Storage Hygiene (Google Drive 30 TB Primary Store)

Bulky activation shards (`.npz`), `16k` SAE weights (`.pt`), and generated multi-chunk `.mp4` corpora are persisted directly to Google Drive (`gdrive:ml-artifacts/sparse-temporal-latching/`) via `gdrive-cli` and `colab-runner --drive-dir`, keeping local workspace storage lightweight (`< 50 MB`).
