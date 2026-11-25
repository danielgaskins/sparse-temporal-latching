"""Publication figure generator (300 DPI) for Studies 1, 2, and 3."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def render_all_figures(results_dir: str | Path, figures_dir: str | Path) -> list[Path]:
    res = Path(results_dir).expanduser().resolve()
    fig_dir = Path(figures_dir).expanduser().resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 300})

    saved: list[Path] = []

    # 1. Study 1: Depth Sweep (57.1% Emergence) + SAE Training Curve
    s1_path = res / "study1_sae_and_depth.json"
    if s1_path.is_file():
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

        layers = sorted(int(k) for k in s1["depth_sweep_auroc"].keys())
        depths = [s1["depth_sweep_auroc"][str(l)]["norm_depth"] for l in layers]
        means = [s1["depth_sweep_auroc"][str(l)]["auroc_mean"] for l in layers]
        stds = [s1["depth_sweep_auroc"][str(l)]["auroc_std"] for l in layers]

        ax1.plot(depths, means, "-o", color="#1f5aa6", lw=2.2, label="Dense Residual Drift Probe (5-fold CV)")
        ax1.fill_between(depths, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color="#1f5aa6", alpha=0.15)
        ax1.scatter([s1["primary_norm_depth"]], [s1["layer16_sae_l1_auroc_mean"]], color="#d9480f", s=95, zorder=5, label=f"16k JumpReLU SAE L1 @ L16 ({s1['layer16_sae_l1_auroc_mean']:.3f})")
        ax1.axvline(0.5714, color="#555555", ls="--", lw=1.1, label="57.1% Planning Depth (L16/28)")
        ax1.set_xlabel("Normalized Video DiT Depth (Layer / 28)")
        ax1.set_ylabel("Pre-Drift Separability (5-Fold CV AUROC)")
        ax1.set_title("(A) Spatiotemporal Drift Emergence Across LTX-Video-2B")
        ax1.grid(alpha=0.25)
        ax1.legend(loc="lower right", fontsize=8.5)

        att = s1["sae_attribution"]
        id_top = att["identity_persistence_scores"][:12]
        dr_top = att["drift_cohens_d"][:12]
        x = np.arange(len(id_top))
        ax2.bar(x - 0.18, id_top, width=0.35, color="#2b8a3e", label="Top Identity Latents (Persistence)")
        ax2.bar(x + 0.18, dr_top, width=0.35, color="#c92a2a", label="Top Drift/Warble Latents (Cohen's d)")
        ax2.set_xlabel("Ranked 16k JumpReLU SAE Latent Index (Top 12 Each)")
        ax2.set_ylabel("Selectivity / Effect Size")
        ax2.set_title(f"(B) Disentangled Identity vs. Drift Latents (R²={att['explained_variance_r2']:.3f}, L0={att['mean_l0']:.1f})")
        ax2.grid(alpha=0.25, axis="y")
        ax2.legend(fontsize=8.5)

        fig.tight_layout()
        p1 = fig_dir / "1_study1_depth_and_sae_anatomy.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1)

    # 2. Study 2: Intra-Chunk Tweedie Lead Time & Inter-Chunk Silent Drift
    s2_path = res / "study2_silent_drift.json"
    if s2_path.is_file():
        s2 = json.loads(s2_path.read_text(encoding="utf-8"))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

        curve = s2["intra_chunk_leadtime_auroc"]
        sigmas = sorted([float(k) for k in curve.keys()], reverse=True)
        steps = [curve[f"{s:.2f}"]["approx_step_of_30"] for s in sigmas]
        sae_auc = [curve[f"{s:.2f}"]["sae_probe_auroc"] for s in sigmas]
        den_auc = [curve[f"{s:.2f}"]["dense_probe_auroc"] for s in sigmas]
        tw_auc = [curve[f"{s:.2f}"]["tweedie_dinov2_auroc"] for s in sigmas]

        ax1.plot(steps, sae_auc, "-o", color="#d9480f", lw=2.3, label="Matched-σ Layer-16 SAE Drift Probe")
        ax1.plot(steps, den_auc, "--s", color="#1f5aa6", lw=1.8, label="Matched-σ Layer-16 Dense Probe")
        ax1.plot(steps, tw_auc, ":^", color="#5c677d", lw=2.0, label="Tweedie Clean-Preview VAE + DINOv2")
        ax1.set_xlabel("Denoising Trajectory Step (0 = Noise σ=1.0 → 30 = Clean σ=0.0)")
        ax1.set_ylabel("AUROC Predicting Final Chunk Drift")
        ax1.set_title("(A) Intra-Chunk Lead Time vs. Same-Step Tweedie DINOv2")
        ax1.grid(alpha=0.25)
        ax1.legend(loc="lower right", fontsize=8.5)

        ic = s2["inter_chunk_next_collapse_auroc"]
        ev = s2["silent_drift_evasion_recovery"]
        bars = [
            ic["chunk1_blackbox_dinov2_monitor"],
            ic["chunk1_layer16_sae_silent_drift"],
            ev["recovery_rate_pct"] / 100.0,
        ]
        labels = ["Chunk-1 Pixel\nDINOv2 Monitor\n(Next-Chunk AUROC)", "Chunk-1 Layer-16\n16k SAE Probe\n(Next-Chunk AUROC)", "SAE Catch Rate on\nDINO-Benign Chunk 1\nSilent Drift"]
        colors = ["#6c757d", "#d9480f", "#2b8a3e"]
        b_objs = ax2.bar(labels, bars, color=colors, width=0.52)
        for b_o, val in zip(b_objs, bars):
            ax2.text(b_o.get_x() + b_o.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontweight="bold", fontsize=9)
        ax2.set_ylim(0, 1.08)
        ax2.set_ylabel("Score / Catch Fraction")
        ax2.set_title("(B) Inter-Chunk 'Silent Drift' Before Pixel Collapse")
        ax2.grid(alpha=0.25, axis="y")

        fig.tight_layout()
        p2 = fig_dir / "2_study2_silent_drift_leadtime.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # 3. Study 3: Consistency vs. Motion Pareto Frontier + Taxonomy Breakdown
    s3_path = res / "study3_circuit_breaker.json"
    if s3_path.is_file():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        ps = s3["pareto_summary"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

        palette = {
            "unsteered": ("#495057", "o", "Unsteered Extend"),
            "stg_medium": ("#f08c00", "s", "Always-On STG (1.5)"),
            "stg_high": ("#e03131", "v", "Always-On High STG (3.2 — Motion Cliff)"),
            "always_dense": ("#7048e8", "D", "Always-On Dense Steer"),
            "closed_dense": ("#1c7ed6", "^", "Closed-Loop Dense Breaker"),
            "closed_sae": ("#2b8a3e", "*", "Closed-Loop Subject-Routed 16k SAE Breaker (Ours)"),
        }
        # Connect STG trajectory to highlight the Motion-Freezing Cliff
        stg_pts = [ps[k] for k in ("unsteered", "stg_medium", "stg_high") if k in ps]
        if len(stg_pts) == 3:
            ax1.plot([p["chunk3_motion_degree"] for p in stg_pts], [p["chunk3_dinov2_sim"] for p in stg_pts], "--", color="#e03131", alpha=0.55, lw=1.5)

        for key, (col, mk, lbl) in palette.items():
            if key not in ps:
                continue
            pt = ps[key]
            sz = 190 if key == "closed_sae" else 95
            ax1.scatter([pt["chunk3_motion_degree"]], [pt["chunk3_dinov2_sim"]], color=col, marker=mk, s=sz, zorder=6, label=f"{lbl} [FPR={pt['gate_false_trigger_benign_pct']:.0f}%]")

        ax1.set_xlabel("Dynamic Motion Degree — RAFT Optical Flow (px/frame) ↑")
        ax1.set_ylabel("Long-Horizon Subject Consistency — Chunk-3 DINOv2 ↑")
        ax1.set_title("(A) Consistency–Dynamism Pareto Frontier (Chunk 3 / ~169 Frames)")
        ax1.grid(alpha=0.25)
        ax1.legend(loc="lower left", fontsize=7.8)

        tax_map = s3["taxonomy_dinov2_chunk3"]
        tax_keys = list(tax_map.keys())
        x = np.arange(len(tax_keys))
        w = 0.25
        ax2.bar(x - w, [tax_map[t]["unsteered"] for t in tax_keys], width=w, color="#868e96", label="Unsteered Extend")
        ax2.bar(x, [tax_map[t]["stg_high"] for t in tax_keys], width=w, color="#f08c00", label="Always-On High STG")
        ax2.bar(x + w, [tax_map[t]["closed_sae"] for t in tax_keys], width=w, color="#2b8a3e", label="Closed-Loop 16k SAE Breaker")
        ax2.set_xticks(x)
        ax2.set_xticklabels([t.replace("_", "\n") for t in tax_keys], fontsize=8.2)
        ax2.set_ylabel("Chunk-3 DINOv2 Subject Similarity ↑")
        ax2.set_title("(B) Long-Horizon Subject Preservation Across 4 Drift Taxonomies")
        ax2.grid(alpha=0.25, axis="y")
        ax2.legend(fontsize=8.2)

        fig.tight_layout()
        p3 = fig_dir / "3_study3_circuit_breaker_pareto.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

    return saved
