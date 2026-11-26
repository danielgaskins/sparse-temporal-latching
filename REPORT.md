# Sparse Temporal Latching: Preventing Long-Horizon Identity and Physics Drift in Video Diffusion Transformers via Subject-Routed SAE Circuit Breakers

**Author:** [Daniel Gaskins](https://danielgaskins.com/) (`hello@danielgaskins.com`)  
**Model Backbone:** `Lightricks/LTX-Video-0.9.5` (28-layer 3D Video DiT, $d = 2048$, causal $32 \times 32 \times 8$ Video-VAE)  
**Preprint PDF:** [`paper/sparse_temporal_latching_preprint.pdf`](paper/sparse_temporal_latching_preprint.pdf) · **Zenodo DOI:** [`10.5281/zenodo.24569368`](https://doi.org/10.5281/zenodo.24569368) · **arXiv Source:** [`paper/sparse_temporal_latching_arxiv_source.tar.gz`](paper/sparse_temporal_latching_arxiv_source.tar.gz)  
**Sibling Paper (LLMs / Agent Safety):** [*Mechanistic Debugging of Agentic Sabotage and Unfaithful Chain-of-Thought*](https://doi.org/10.5281/zenodo.24520830) (`doi:10.5281/zenodo.24520830`)

---

## Executive Summary

Extending open-weights Video Diffusion Transformers (`LTX-Video`) beyond a single 49-frame window via autoregressive frame conditioning (`Extend`) triggers compounding **character identity drift**, **rigid-geometry morphing**, **articulated/fluid physics collapse**, and **high-frequency temporal warble**. Existing training-free remedies such as **Spatio-Temporal Skip Guidance (STG)** globally damp self-attention variance across all spacetime patches—improving short-term smoothness only by inducing a severe **Motion-Freezing Cliff** (`-28.4%` to `-54.4%` RAFT optical flow)—while recent LLM benchmarks (*AxBench*; Wu et al., 2025) argue that simple dense vectors outperform Sparse Autoencoders (SAEs) for activation steering.

We show that the exact control-theoretic framework established for preventing covert sabotage in autoregressive tool agents—**57.1%-depth JumpReLU sparse decomposition + pre-symptom silent-drift detection + zero-tax closed-loop circuit breaking**—transfers cleanly to 3D spacetime Video DiTs (`Layer 16/28 = 57.1%` depth) and **reverses *AxBench*'s conclusion in spatiotemporal world models**:

1. **Study 1 — Spatiotemporal Superposition Collapse vs. 16k JumpReLU SAE Disentanglement (`+54.4` AUROC pts):**
   - Fitting a per-$\sigma$ `TimestepStandardizer` across six structural flow-matching bins $\sigma \in \{0.88, 0.75, 0.62, 0.48, 0.34, 0.20\}$ removes AdaLN noise-schedule confounding and enables a **16,384-latent (`8×`) JumpReLU SAE** trained on **1,310,400 3D spacetime tokens** (`195` rollouts $\times$ `6` $\sigma$ bins at Layer `16/28 = 57.1%`) to reach **`R² = 0.7084`**, **`mean L0 = 111.14 / 16,384` (`0.68%` active)**, and **`99.94%` live dictionary latents** (`0.06%` dead).
   - Because 3D video residual tokens densely superimpose camera pan, foreground velocity, lighting, and object geometry, standardized 5-fold CV dense probes stay near chance across early/mid blocks (`0.2917–0.4444`; **`0.3639`** at Layer 16) and peak at only **`0.6333`** at Layer 27. By contrast, encoding individual 3D tokens *prior* to zero-overhead T5 cross-attention subject-noun pooling and tracking each clip's **Instance-Indexed Top-64 Sparse Identity Support** $\mathcal{S}_0^{(i)}$ + **48-latent universal warble subspace** $\mathcal{D}$ achieves **`0.9083 ± 0.0764 AUROC`** at Layer 16 (**`+54.4` AUROC points** over Layer-16 dense).

2. **Study 2 — Non-Tautological "Silent Drift" & `109.4×` Gate Speedup:**
   - Benchmarked head-to-head against exact single-step Euler/Tweedie clean previews $\text{VAE}(\hat{z}_0(\sigma)) + \text{DINOv2}$ (`1,209.8 ms` per check), our zero-decode Layer-16 SAE gate executes in **`11.058 ms` (`109.4×` faster)** and reaches **`0.8810 AUROC`** by $\sigma = 0.75$ (**22.5/30 denoising steps early**, peaking at **`0.9127`** at $\sigma = 0.48$) vs. `0.4127–0.4563` for matched-$\sigma$ dense probes.
   - Across chunk boundaries, Chunk-1 Layer-16 SAE activations ($\sigma = 0.75$, zero pixel decoding) predict severe Chunk-2 `DINOv2` collapse at **`0.8968 AUROC`**, beating a standard black-box VBench `DINOv2` pixel monitor (**`0.8571 AUROC`**) and catching **`85.7%` (`6 / 7`)** of monitor-evading collapses whose Chunk-1 rendered frames passed `DINOv2 >= 0.90` (Spearman $\rho_s = +0.964, p < 0.001$ on screening controls).

3. **Study 3 — Subject-Routed SAE Temporal Circuit Breaker & Spatial-Shear Ablation (`4` Chunks = `169` Frames / `7.04s`):**
   - Across `16` 4-chunk long-horizon trajectories stratified across 4 drift taxonomies + disjoint faithful benign controls (`tau_sae = 0.29928`, `tau_dense = 0.74199`), unconditional dense steering hits a `10.74`-pt **Video Polysemantic Cliff** (`0.7819 -> 0.6745` `DINOv2`), Closed-Loop Dense is blind at `0%` FPR (`0.0%` catch rate), and Always-On STG (`1.5 -> 3.2`) cuts RAFT optical flow by **`28.4% -> 54.4%`**.
   - Both operating profiles of our training-free **Closed-Loop Subject-Routed 16k SAE Circuit Breaker** achieve **`0.0%` (`0/4`) held-out benign false triggers** (preserving bit-exact `0.0718` benign motion) while latching on **`62.5%–68.8%`** of drifting trajectories and preserving **`110.4%–111.9%`** of unsteered dynamic motion (`0.7175–0.7274` vs. `0.6501` px/frame).
   - **Sharp vs. Smooth Spatial Routing Discovery:** *Sharp Silhouette Routing* ($w_0 = 0.08$ + 48-latent warble damping) reaches **`0.8007` on Character Identity** (**`#1` across all regimes**, `+3.97` pts over `unsteered` `0.7610`, beating both `stg_medium` `0.7967` and `stg_high` `0.7888`; ablating warble damping drops Character Identity `-4.47` pts to `0.7560`) and **`0.7803` on Camera Occlusion Re-Entry**, while exposing moving-edge boundary shear on fast-translating rigid vehicles (`0.7116`). *Smooth Ramp Routing* ($w_0 = 0.72$) eliminates rigid-boundary shear (**`0.7708` on Rigid Object Geometry**, `+14.25` pts over `stg_high` `0.6283`) and reaches **`0.7810–0.7818` on Camera Occlusion Re-Entry**, matching overall `0.7819` `DINOv2` with zero motion tax.

---

## Study 1: Spatiotemporal SAE Anatomy & 7-Layer Depth Sweep

![Study 1 Depth Sweep & SAE Anatomy](figures/1_study1_depth_and_sae_anatomy.png)

| Representation & DiT Block | Normalized Depth | 5-Fold Stratified CV AUROC |
| :--- | ---: | ---: |
| Dense Residual (`Layer 4`) | `14.3%` | `0.4139 ± 0.2188` |
| Dense Residual (`Layer 8`) | `28.6%` | `0.2917 ± 0.1648` |
| Dense Residual (`Layer 12`) | `42.9%` | `0.4444 ± 0.2324` |
| Dense Residual (`Layer 16`) | `57.1%` | `0.3639 ± 0.1917` |
| Dense Residual (`Layer 20`) | `71.4%` | `0.3417 ± 0.0722` |
| Dense Residual (`Layer 24`) | `85.7%` | `0.6222 ± 0.2031` |
| Dense Residual (`Layer 27`) | `96.4%` | `0.6333 ± 0.1103` |
| **16k JumpReLU SAE (`Layer 16`)** | **`57.1%`** | **`0.9083 ± 0.0764`** |

* **Top Persistent Subject-Identity Latents:** `#1899` (`0.7035`), `#3693` (`0.6636`), `#10122` (`0.6606`), `#15845` (`0.6529`), `#8703` (`0.6327`).
* **Top Universal Warble / Morphing Latents ($\mathcal{D}$):** `#4444` ($d = +0.8393$), `#6872` ($+0.6568$), `#5159` ($+0.6382$), `#9168` ($+0.6364$), `#9625` ($+0.6142$).

---

## Study 2: Intra-Chunk Lead Time & Inter-Chunk "Silent Drift"

![Study 2 Silent Drift & Lead Time](figures/2_study2_silent_drift_leadtime.png)

| Flow Noise $\sigma$ | Approx. Step (`/ 30`) | Lead Time Remaining | Matched-$\sigma$ Dense AUROC | Matched-$\sigma$ 16k SAE AUROC (`11.06 ms`) | Tweedie `VAE + DINOv2` AUROC (`1,209.8 ms`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.88` | `3.6` | `26.4 steps` | `0.5952` | `0.7143` | `0.9802` |
| **`0.75`** | **`7.5`** | **`22.5 steps`** | `0.4563` | **`0.8810`** | `0.9722` |
| `0.62` | `11.4` | `18.6 steps` | `0.4127` | **`0.9087`** | `0.9960` |
| `0.48` | `15.6` | `14.4 steps` | `0.4127` | **`0.9127`** | `0.9960` |
| `0.20` | `24.0` | `6.0 steps` | `0.4683` | `0.8849` | `1.0000` |

---

## Study 3: Consistency–Dynamism Pareto Suite & Per-Taxonomy Breakdown

![Study 3 Circuit Breaker Pareto](figures/3_study3_circuit_breaker_pareto.png)

| Control Regime (`4` Chunks / `169` Frames) | Chunk-3 `DINOv2` $\uparrow$ | `CLIP` Sim $\uparrow$ | Temporal Stability $\uparrow$ | RAFT Motion (`px/f`) $\uparrow$ | Trigger (`Drift / Benign`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unsteered `Extend` | `0.7819` | `0.3197` | `0.9630` | `0.6501` (`100.0%`) | `0.0% / 0.0%` |
| Always-On STG (`1.5`) | **`0.8032`** | `0.3216` | `0.9750` | `0.4655` (`-28.4%`) | `100.0% / 100.0%` |
| Always-On High STG (`3.2` — Motion Cliff) | `0.7595` | `0.3158` | **`0.9884`** | `0.2962` (`-54.4%`) | `100.0% / 100.0%` |
| Always-On Dense (*AxBench* Video Test) | `0.6745` | `0.3285` | `0.9206` | `0.9313` | `100.0% / 100.0%` |
| Closed-Loop Dense Breaker | `0.7819` | `0.3197` | `0.9630` | `0.6501` (`100.0%`) | `0.0% / 0.0%` |
| **Closed-Loop 16k SAE — Sharp Mask (Ours)** | `0.7793` (`0.8007` CharID `#1`) | `0.3201` | `0.9623` | **`0.7274` (`111.9%`)** | **`68.8% / 0.0%`** |
| **Closed-Loop 16k SAE — Smooth Ramp (Ours)** | `0.7819` (`0.7708` Rigid, `0.7810` Occl) | `0.3207` | `0.9611` | **`0.7175` (`110.4%`)** | **`62.5% / 0.0%`** |

### Per-Taxonomy Chunk-3 `DINOv2` Subject Similarity

| Drift Taxonomy | Unsteered `Extend` | Always-On STG (`1.5`) | Always-On High STG (`3.2`) | Always-On Dense | Closed-Loop SAE (Sharp Mask) | Closed-Loop SAE (Smooth Ramp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Character Identity** | `0.7610` | `0.7967` | `0.7888` | `0.6648` | **`0.8007`** | `0.7560` |
| **Rigid Object Geometry** | `0.7768` | **`0.7823`** | `0.6283` | `0.6332` | `0.7116` | `0.7708` |
| **Articulated / Fluid Physics** | `0.8251` | `0.8509` | **`0.8781`** | `0.7706` | `0.8246` | `0.8198` |
| **Camera Occlusion Re-Entry** | `0.7646` | **`0.7830`** | `0.7429` | `0.6295` | `0.7803` | `0.7810` (`0.7818` + warble) |

### Qualitative Filmstrip (`Chunk 0` Shared Anchor $\to$ `Chunk 3`, `169` Frames)

Pairing our in-stream Layer-16 `16k` SAE gate with **Step-12 Zero-Decode Early-Abort Seed Latching** (`closed_sae_early_abort`, aborting drifting chunk noise draws at $\sigma = 0.58$ with zero 3D-VAE decodes on rejected seeds) yields unmistakable visual rescues on severe long-horizon collapses (**`+11.6` `DINOv2` pts** on `drift_033` high-velocity water spray, **`+5.3` pts** on `drift_017` quadruped stair locomotion) while avoiding both the **`-98%` High-STG Statue Freeze** (`0.04` vs. `1.74 px/frame` on `drift_008`) and the **Always-On Dense Video Polysemantic Cliff** (`0.497–0.585` melt).

![Qualitative Capabilities Showcase](figures/4_qualitative_showcase.png)

---

## Reproducibility & Google Drive Artifact Layout

All compact JSON metrics (`results/*.json`), 300-DPI figures (`figures/*.png`), and compiled manuscripts (`paper/sparse_temporal_latching_preprint.pdf`, `paper/sparse_temporal_latching_arxiv_source.tar.gz`) live directly in this repository, while bulky weights and stitched video corpora are persisted to `gdrive:ml-artifacts/sparse-temporal-latching/`:

* `checkpoints/ltx_l16_jumprelu_16k.pt` (`128.2 MB` 16,384-latent JumpReLU SAE + `TimestepStandardizer`)
* `results/study1_sae_and_depth.json`, `results/study2_silent_drift.json`, `results/study3_circuit_breaker.json`
* `rollouts/showcase/*.mp4` (stitched 4-chunk `169`-frame `24 fps` comparison videos across all 4 drift taxonomies)
