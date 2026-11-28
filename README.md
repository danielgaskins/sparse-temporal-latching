# Sparse Temporal Latching (`LTX-Video` 3D DiT Mechanistic Control Suite)

[![Case Study](https://img.shields.io/badge/Case_Study-danielgaskins.com-8cbf24.svg)](https://danielgaskins.com/sparse-temporal-latching.html)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/sparse_temporal_latching_preprint.pdf)
[![YouTube Overview](https://img.shields.io/badge/YouTube-8m_Overview-ff0000.svg)](https://youtu.be/hLvGv44Wbgo)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24596273.svg)](https://doi.org/10.5281/zenodo.24596273)
[![arXiv Source](https://img.shields.io/badge/arXiv-LaTeX_Bundle-b31b1b.svg)](paper/sparse_temporal_latching_arxiv_source.tar.gz)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Preventing Long-Horizon Identity and Physics Drift in Video Diffusion Transformers via Subject-Routed SAE Circuit Breakers**  
*Author:* [Daniel Gaskins](https://danielgaskins.com/) · *Interactive Video Case Study:* [danielgaskins.com/sparse-temporal-latching.html](https://danielgaskins.com/sparse-temporal-latching.html) · *Video Overview (8:02):* [Watch on YouTube](https://youtu.be/hLvGv44Wbgo) · *Preprint & Archive DOI:* [`10.5281/zenodo.24596273`](https://doi.org/10.5281/zenodo.24596273) · *PDF:* [`paper/sparse_temporal_latching_preprint.pdf`](paper/sparse_temporal_latching_preprint.pdf) · *Full Report:* [`REPORT.md`](REPORT.md) · *Companion LLM Paper:* [`10.5281/zenodo.24596272`](https://doi.org/10.5281/zenodo.24596272)

![X-Ray Silent-Drift Monitor & Step-12 SAE Early-Abort Rescue](figures/showcase_xray_rescue.gif)

![Complete 4-Way Motion Freeze & Dense Polysemantic Cliff](figures/showcase_4way_motion_freeze.gif)

---

## Key Results on `Lightricks/LTX-Video-0.9.5` (Single 24 GB NVIDIA L4 GPU)

1. **57.1% Planning Depth Disentanglement (`Study 1`, [`results/study1_sae_and_depth.json`](results/study1_sae_and_depth.json)):**
   - Per-$\sigma$ `TimestepStandardizer` + **16,384-latent JumpReLU SAE** trained on **1,310,400** 3D spacetime tokens (`195` rollouts $\times$ `6` $\sigma$ bins at `Layer 16/28 = 57.1%` depth): **`R² = 0.7084`**, **`mean L0 = 111.14`** (`0.68%` active), **`99.94%` live dictionary** (`0.06%` dead).
   - Dense residual probes collapse across mid-network blocks due to camera/motion superposition (`0.3639` AUROC at Layer 16; `0.6333` max at Layer 27), whereas **Instance-Indexed Top-64 Sparse Identity Support + 48-Latent Warble Subspace** reaches **`0.9083 ± 0.0764 AUROC`** at Layer 16 (**`+54.4` AUROC points**).
2. **Non-Tautological "Silent Drift" & `109.4×` Speedup (`Study 2`, [`results/study2_silent_drift.json`](results/study2_silent_drift.json)):**
   - In-stream Layer-16 SAE gate executes in **`11.06 ms`** vs. **`1,209.8 ms`** for Tweedie `VAE + DINOv2` clean-preview decoding (**`109.4×` faster**), reaching **`0.8810 AUROC`** 22.5 denoising steps early ($\sigma = 0.75$; **`0.9127`** at $\sigma = 0.48$).
   - Zero-decode Chunk-1 SAE signals predict next-chunk collapse at **`0.8968 AUROC`** (vs. **`0.8571`** for a black-box VBench `DINOv2` pixel monitor) and catch **`85.7%` (`6 / 7`)** of collapses whose Chunk-1 rendered frames pass `DINOv2 >= 0.90` ($\rho_s = +0.964, p < 0.001$ on screening controls).
3. **Closed-Loop Subject-Routed SAE Circuit Breaker (`Study 3`, [`results/study3_circuit_breaker.json`](results/study3_circuit_breaker.json)):**
   - Reverses *AxBench* in 3D Video DiTs: unconditional dense steering hits a `-10.74` pt **Video Polysemantic Cliff** (`0.7819 -> 0.6745` `DINOv2`), Closed-Loop Dense is blind at `0%` FPR (`0.0%` catch rate), and Always-On STG (`1.5 -> 3.2`) cuts RAFT optical flow **`-28.4% -> -54.4%`**.
   - Achieves **`0.0%` held-out benign false-trigger rate** (`0/4` faithful controls, bit-exact `0.0718` motion) while preserving **`110.4%–111.9%`** of dynamic optical flow (`0.7175–0.7274` vs. `0.6501` px/frame), lifting **Character Identity to `0.8007`** (`#1` overall, `+3.97` pts over unsteered) and **Camera Occlusion Re-Entry to `0.7810–0.7818`**, and isolating a sharp-vs.-smooth mask shear tradeoff on translating rigid geometry (`0.7116` sharp vs. `0.7708` smooth ramp vs. `0.6283` high STG).

---

## Qualitative Capabilities (`4` Chunks / `169` Frames on `LTX-Video-0.9.5`)

- **Step-12 Zero-Decode SAE Early-Abort Seed Latching (`closed_sae_early_abort`):** Aborting drifting chunk noise seeds at Step `12/30` ($\sigma = 0.58$, zero 3D-VAE decodes on rejected candidates) via our in-stream Layer-16 `16k` SAE gate rescues severe long-horizon drift (**`+11.6` `DINOv2` pts** on high-velocity water-spray physics `drift_033`, **`+5.3` pts** on quadruped stair locomotion `drift_017`) while imposing **`0%` tax** on faithful chunks (`1.74 px/f` full mountain climb vs. `0.04 px/f` `-98%` High-STG statue freeze on `drift_008`).

![Qualitative Capabilities Filmstrip](figures/4_qualitative_showcase.png)

---

## Quickstart & Reproducible CLI

```bash
pip install -e .
pytest -q tests/test_stl_pipeline.py

# End-to-end 3-study pipeline (automatically syncs checkpoints & showcase MP4s with Google Drive if configured)
python -m sparse_temporal_latching.cli build-data
python -m sparse_temporal_latching.cli run-study1 --n-train-clips 195
python -m sparse_temporal_latching.cli run-study2 --n-eval-drift 32
python -m sparse_temporal_latching.cli run-study3 --n-eval-drift 16 --n-eval-controls 16
python -m sparse_temporal_latching.cli export-showcase --scenarios drift_016 drift_047 drift_015
python -m sparse_temporal_latching.cli plot-all
```

## Repository Structure

```text
sparse-temporal-latching/
├── src/sparse_temporal_latching/
│   ├── config.py          # LTX-Video-0.9.5 28-layer geometry, 6 flow-matching sigma bins, SAE hyperparameters
│   ├── jumprelu_sae.py    # Per-sigma TimestepStandardizer + 16,384-latent STE JumpReLU SAE + attribution
│   ├── dit_hooks.py       # Zero-overhead T5 subject noun routing, STG skip context & Closed-Loop SAE Breaker
│   ├── ltx_engine.py      # Two-phase RAM/VRAM-disciplined LTX engine, Tweedie z_hat_0 preview & MP4 stitching
│   ├── metrics.py         # DINOv2-ViT-B/14, CLIP-ViT-B/32, RAFT-Small optical flow & Laplacian stability
│   ├── pipeline.py        # Studies 1, 2, and 3 orchestrators with Google Drive checkpointing
│   └── plotting.py        # 300-DPI publication figure suite
├── results/               # JSON empirical telemetry for Studies 1, 2, and 3
├── figures/               # 300-DPI PNG figures
├── paper/                 # Two-column Typst PDF preprint + self-contained arXiv LaTeX bundle
└── tests/                 # Unit tests covering standardizer, JumpReLU STE grads, hooks & metrics
```

## Citation

```bibtex
@article{gaskins2026sparsetemporallatching,
  title   = {Sparse Temporal Latching: Preventing Long-Horizon Identity and Physics Drift in Video Diffusion Transformers via Subject-Routed SAE Circuit Breakers},
  author  = {Gaskins, Daniel},
  year    = {2026},
  doi     = {10.5281/zenodo.24596273},
  url     = {https://danielgaskins.com/sparse-temporal-latching.html}
}
```

## License

MIT License; see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
