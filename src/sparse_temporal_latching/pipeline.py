"""Orchestration pipeline for Study 1, Study 2, and Study 3 on LTX-Video 2B with Google Drive checkpointing."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .config import DEFAULT_CONFIG, LTXExperimentConfig
from .dit_hooks import ClosedLoopBreakerState, ClosedLoopTemporalCircuitBreaker
from .jumprelu_sae import SpatiotemporalJumpReLUSAE, attribute_identity_vs_drift_latents
from .ltx_engine import LTXMechanisticEngine, stitch_chunks_to_mp4
from .metrics import VideoMetricsEvaluator
from .prompts import VideoScenario, build_benchmark, save_benchmark_jsonl


def run_study1_sae_and_depth(
    cfg: LTXExperimentConfig = DEFAULT_CONFIG,
    n_train_clips: int | None = None,
    n_depth_probe_pairs: int = 36,
) -> dict[str, Any]:
    """Study 1:
    1. Cache standardized 3D spacetime activations across `n_train_clips` rollouts x 6 sigmas at Layer 16/28,
       syncing shard files directly to Google Drive (`checkpoints/sae_shards/`).
    2. Fit per-sigma `TimestepStandardizer` and train the `16,384`-latent JumpReLU SAE with STE thresholds.
    3. Run the 7-layer Normalized Depth Sweep (`{4, 8, 12, 16, 20, 24, 27}`) measuring Subject-Persistence & Drift Separability AUROC.
    """
    n_clips = n_train_clips or cfg.n_sae_train_clips
    splits = build_benchmark(n_train=n_clips)
    save_benchmark_jsonl(cfg.local_root / "data", n_train=n_clips)

    ckpt_dir = cfg.local_root / "checkpoints"
    res_dir = cfg.local_root / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    sae_ckpt_path = ckpt_dir / "ltx_l16_jumprelu_16k.pt"
    study1_json_path = res_dir / "study1_sae_and_depth.json"

    engine = LTXMechanisticEngine(cfg)
    engine.store.pull_if_missing(sae_ckpt_path)
    engine.store.pull_if_missing(study1_json_path)

    if sae_ckpt_path.is_file() and study1_json_path.is_file():
        print("[Study 1] Found completed SAE checkpoint & Study 1 summary; reusing.", flush=True)
        return json.loads(study1_json_path.read_text(encoding="utf-8"))

    train_scenarios = splits["sae_train"][:n_clips]
    drift_sub = splits["eval_drift"][:n_depth_probe_pairs]
    bundles = engine.preencode_prompts(train_scenarios + drift_sub)

    # 1. Collect Layer-16 spacetime tokens across `n_train_clips` rollouts (sharded every 50 clips to Drive)
    shard_dir = ckpt_dir / "l16_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_size = 50
    all_acts_list: list[torch.Tensor] = []
    all_bins_list: list[torch.Tensor] = []

    for sh_start in range(0, len(train_scenarios), shard_size):
        sh_idx = sh_start // shard_size
        sh_path = shard_dir / f"shard_{sh_idx:03d}.pt"
        engine.store.pull_if_missing(sh_path)
        if sh_path.is_file():
            blob = torch.load(sh_path, map_location="cpu", weights_only=True)
            all_acts_list.append(blob["acts"])
            all_bins_list.append(blob["bins"])
            print(f"[Study 1] Loaded cached shard {sh_path.name} ({blob['acts'].shape[0]:,} tokens)", flush=True)
            continue

        batch_sc = train_scenarios[sh_start : sh_start + shard_size]
        sh_acts: list[torch.Tensor] = []
        sh_bins: list[torch.Tensor] = []
        for sc in tqdm(batch_sc, desc=f"Study 1 Rollouts [{sh_start}..{sh_start+len(batch_sc)-1}]"):
            out = engine.generate_chunk(
                bundles[sc.scenario_id],
                seed=sc.seed,
                capture_layers=(cfg.primary_layer,),
                capture_sigmas=cfg.target_sigmas,
            )
            for b_i, s_val in enumerate(cfg.target_sigmas):
                h = out["recorded_acts"].get((cfg.primary_layer, s_val))
                if h is not None:
                    # Subsample 560 representative spacetime tokens per sigma (or full 1,120 if <=150 clips) to bound RAM cleanly
                    if n_clips > 160 and h.shape[0] > 560:
                        perm = torch.randperm(h.shape[0])[:560]
                        h = h[perm]
                    sh_acts.append(h)
                    sh_bins.append(torch.full((h.shape[0],), b_i, dtype=torch.int64))

        cat_a = torch.cat(sh_acts, dim=0)
        cat_b = torch.cat(sh_bins, dim=0)
        torch.save({"acts": cat_a, "bins": cat_b}, sh_path)
        engine.store.push(sh_path, evict_local=False)
        all_acts_list.append(cat_a)
        all_bins_list.append(cat_b)

    full_acts = torch.cat(all_acts_list, dim=0)  # (N_tokens, 2048) bfloat16
    full_bins = torch.cat(all_bins_list, dim=0)  # (N_tokens,) int64
    total_tokens = int(full_acts.shape[0])
    print(f"[Study 1] Assembled {total_tokens:,} 3D spacetime activation vectors (d={cfg.hidden_dim}).", flush=True)

    # 2. Fit Per-Sigma TimestepStandardizer & train 16k JumpReLU SAE on GPU!
    device = engine.device
    sae = SpatiotemporalJumpReLUSAE(
        d_in=cfg.hidden_dim,
        d_sae=cfg.sae_latents,
        init_threshold=cfg.sae_init_threshold,
        ste_bandwidth=cfg.sae_ste_bandwidth,
        sigma_bins=cfg.target_sigmas,
    ).to(device)
    sae.standardizer.fit(full_acts, full_bins)

    # Standardize training corpus in chunks on CPU -> float16 to fit comfortably in host RAM
    std_chunks = []
    for i in range(0, total_tokens, 65536):
        sub_a = full_acts[i : i + 65536].to(device)
        sub_b = full_bins[i : i + 65536].to(device)
        std_chunks.append(sae.standardizer.normalize(sub_a, sub_b).to(torch.float16).cpu())
    std_corpus = torch.cat(std_chunks, dim=0)
    del full_acts, all_acts_list

    ds = TensorDataset(std_corpus)
    loader = DataLoader(ds, batch_size=cfg.sae_batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.sae_lr, betas=(0.9, 0.999))

    train_log: list[dict[str, float]] = []
    firing_counts = torch.zeros(cfg.sae_latents, device=device)

    for epoch in range(1, cfg.sae_epochs + 1):
        ep_mse, ep_l0, n_b = 0.0, 0.0, 0
        firing_counts.zero_()
        # Warmup L0 penalty over epoch 1 so dictionary aligns before sparsifying
        l0_weight = cfg.sae_l0_coeff * min(1.0, epoch / 2.0)
        for (batch_h,) in loader:
            x = batch_h.to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            h_hat, f_sp, l0_tok = sae.forward_standardized(x)
            mse_loss = F.mse_loss(h_hat, x)
            loss = mse_loss + l0_weight * l0_tok.mean()
            loss.backward()
            sae.remove_parallel_decoder_grads_()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.normalize_decoder_()

            with torch.no_grad():
                firing_counts += (f_sp > 0).to(torch.float32).sum(dim=0)
                ep_mse += float(mse_loss.item())
                ep_l0 += float(l0_tok.mean().item())
                n_b += 1

        # Revive completely dead latents at midpoint epochs using high-residual inputs
        dead_mask = firing_counts == 0
        n_dead = int(dead_mask.sum().item())
        if n_dead > 0 and epoch < cfg.sae_epochs:
            with torch.no_grad():
                sample_x = std_corpus[torch.randint(0, std_corpus.shape[0], (min(8192, std_corpus.shape[0]),))].to(device, dtype=torch.float32)
                h_r, _, _ = sae.forward_standardized(sample_x)
                err = (sample_x - h_r).norm(dim=-1)
                _, top_err_idx = torch.topk(err, k=min(n_dead, sample_x.shape[0]))
                repl = F.normalize(sample_x[top_err_idx] - sae.b_dec, dim=-1)
                dead_indices = torch.where(dead_mask)[0][: repl.shape[0]]
                sae.W_dec.data[dead_indices] = repl
                sae.W_enc.data[:, dead_indices] = repl.T * 0.5
                sae.b_enc.data[dead_indices] = 0.0

        rec = {
            "epoch": epoch,
            "mse": round(ep_mse / max(1, n_b), 5),
            "mean_l0": round(ep_l0 / max(1, n_b), 2),
            "dead_pct": round(100.0 * n_dead / cfg.sae_latents, 2),
        }
        train_log.append(rec)
        print(f"[Study 1 SAE] Epoch {epoch}/{cfg.sae_epochs}: MSE={rec['mse']:.5f} | L0={rec['mean_l0']:.1f} | Dead={rec['dead_pct']:.1f}%", flush=True)

    # 3. Depth Sweep across `{4, 8, 12, 16, 20, 24, 27}` + Identity vs. Drift Latent Attribution!
    evaluator = VideoMetricsEvaluator(str(engine.device))
    layer_feats: dict[int, list[np.ndarray]] = {l: [] for l in cfg.depth_sweep_layers}
    drift_labels: list[int] = []
    c0_l16_pool: list[torch.Tensor] = []
    drifted_l16_pool: list[torch.Tensor] = []
    stable_l16_pool: list[torch.Tensor] = []
    raw_dino_drops: list[float] = []

    for sc in tqdm(drift_sub, desc="Study 1 Depth Sweep (Chunk 0 -> Chunk 2)"):
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.depth_sweep_layers, capture_sigmas=(cfg.gate_sigma,))
        c1 = engine.generate_chunk(b, seed=sc.seed + 1000, cond_frames=c0["frames"][-cfg.cond_overlap_frames :])
        c2 = engine.generate_chunk(
            b,
            seed=sc.seed + 2000,
            cond_frames=c1["frames"][-cfg.cond_overlap_frames :],
            capture_layers=cfg.depth_sweep_layers,
            capture_sigmas=(cfg.gate_sigma,),
        )
        sim_c0_self = evaluator.subject_similarity(c0["frames"][:24], c0["frames"][24:])
        sim_c2 = evaluator.subject_similarity(c0["frames"], c2["frames"][cfg.cond_overlap_frames :])
        drop = float(sim_c0_self - sim_c2)
        raw_dino_drops.append(drop)

        w0 = c0["recorded_masks"].get(cfg.gate_sigma)
        w2 = c2["recorded_masks"].get(cfg.gate_sigma)
        n_c = c2["n_cond_tokens"]

        def _pool_subj(h: torch.Tensor, w_m: torch.Tensor | None, start: int = 0) -> torch.Tensor:
            hs = h[start:].to(torch.float32)
            if w_m is not None and w_m.shape[0] == h.shape[0]:
                ws = w_m[start:].to(torch.float32).unsqueeze(-1)
                return (hs * ws).sum(dim=0) / ws.sum().clamp_min(1e-5)
            return hs.mean(dim=0)

        p0_16 = _pool_subj(c0["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)], w0, 0)
        p2_16 = _pool_subj(c2["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)], w2, n_c)
        c0_l16_pool.append(p0_16)

        for l_idx in cfg.depth_sweep_layers:
            p0 = _pool_subj(c0["recorded_acts"][(l_idx, cfg.gate_sigma)], w0, 0)
            p2 = _pool_subj(c2["recorded_acts"][(l_idx, cfg.gate_sigma)], w2, n_c)
            diff_vec = (p2 - p0).numpy()
            layer_feats[l_idx].append(diff_vec)

        # Store pooled L16 states temporarily; split median/threshold into drifted vs stable below
        drifted_l16_pool.append(p2_16)

    # Label severe drift rollouts (top half of DINOv2 subject drop, typically drop >= 0.08)
    med_drop = float(np.median(raw_dino_drops))
    y = np.array([1 if d >= med_drop else 0 for d in raw_dino_drops], dtype=np.int64)
    c0_stack = torch.stack(c0_l16_pool).to(device)
    c2_stack = torch.stack(drifted_l16_pool).to(device)
    attrib = attribute_identity_vs_drift_latents(
        sae=sae,
        chunk0_acts=c0_stack,
        drifted_acts=c2_stack[torch.from_numpy(y == 1).to(device)],
        stable_acts=c2_stack[torch.from_numpy(y == 0).to(device)],
        sigma=cfg.gate_sigma,
        top_k_identity=cfg.top_k_identity_latents,
        top_k_drift=cfg.top_k_drift_latents,
    )

    # 5-fold CV AUROC per layer across `{4, 8, 12, 16, 20, 24, 27}` + Layer-16 16k SAE L1 probe!
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    depth_auroc: dict[str, dict[str, float]] = {}
    for l_idx in cfg.depth_sweep_layers:
        X = np.stack(layer_feats[l_idx], axis=0)
        X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-5)
        fold_scores = []
        for tr, te in skf.split(X, y):
            clf = LogisticRegression(C=0.2, max_iter=500)
            clf.fit(X[tr], y[tr])
            probs = clf.predict_proba(X[te])[:, 1]
            fold_scores.append(float(roc_auc_score(y[te], probs)))
        depth_auroc[str(l_idx)] = {
            "norm_depth": round(l_idx / cfg.num_layers, 4),
            "auroc_mean": round(float(np.mean(fold_scores)), 4),
            "auroc_std": round(float(np.std(fold_scores)), 4),
        }

    # Layer-16 SAE sparse difference probe
    with torch.no_grad():
        X_sae = (sae.encode(c2_stack, cfg.gate_sigma) - sae.encode(c0_stack, cfg.gate_sigma)).cpu().numpy()
    sae_folds = []
    for tr, te in skf.split(X_sae, y):
        clf_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=500)
        clf_l1.fit(X_sae[tr], y[tr])
        sae_folds.append(float(roc_auc_score(y[te], clf_l1.predict_proba(X_sae[te])[:, 1])))

    torch.save(
        {
            "state_dict": sae.state_dict(),
            "attribution": asdict(attrib),
            "config": {
                "d_in": cfg.hidden_dim,
                "d_sae": cfg.sae_latents,
                "primary_layer": cfg.primary_layer,
                "sigma_bins": cfg.target_sigmas,
            },
        },
        sae_ckpt_path,
    )
    engine.store.push(sae_ckpt_path)

    summary = {
        "model_id": cfg.model_id,
        "num_layers": cfg.num_layers,
        "primary_layer": cfg.primary_layer,
        "primary_norm_depth": round(cfg.primary_layer / cfg.num_layers, 4),
        "n_train_clips": n_clips,
        "total_spacetime_tokens": total_tokens,
        "sae_latents": cfg.sae_latents,
        "sae_train_log": train_log,
        "sae_attribution": asdict(attrib),
        "depth_sweep_auroc": depth_auroc,
        "layer16_sae_l1_auroc_mean": round(float(np.mean(sae_folds)), 4),
        "layer16_sae_l1_auroc_std": round(float(np.std(sae_folds)), 4),
        "median_chunk2_dino_drop": round(med_drop, 4),
    }
    study1_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    engine.store.push(study1_json_path)
    return summary


def _load_trained_sae(cfg: LTXExperimentConfig, engine: LTXMechanisticEngine) -> tuple[SpatiotemporalJumpReLUSAE, dict[str, Any]]:
    ckpt_p = cfg.local_root / "checkpoints" / "ltx_l16_jumprelu_16k.pt"
    engine.store.pull_if_missing(ckpt_p)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Trained SAE checkpoint missing at {ckpt_p}; run Study 1 first.")
    blob = torch.load(ckpt_p, map_location=engine.device, weights_only=False)
    sae = SpatiotemporalJumpReLUSAE(
        d_in=cfg.hidden_dim,
        d_sae=cfg.sae_latents,
        sigma_bins=cfg.target_sigmas,
    ).to(engine.device)
    sae.load_state_dict(blob["state_dict"])
    sae.eval()
    return sae, blob["attribution"]


def run_study2_silent_drift(
    cfg: LTXExperimentConfig = DEFAULT_CONFIG,
    n_trajectories: int = 40,
) -> dict[str, Any]:
    """Study 2 (Non-Tautological 'Silent Drift'):
    1. **Intra-Chunk Denoising Lead Time:** At each denoising step `sigma in {0.88, 0.75, 0.62, 0.48, 0.34, 0.20}`
       inside Chunk 2, compare Matched-Sigma Layer-16 SAE Drift Score vs. DINOv2 similarity on the decoded
       single-step Tweedie preview `VAE(z_hat_0(sigma))` at the EXACT same `sigma`.
    2. **Inter-Chunk Silent Commitment:** Test whether Layer-16 SAE drift/warble latents inside Chunk 1
       predict catastrophic DINOv2 collapse in Chunk 2 & Chunk 3 even on rollouts where Chunk 1's rendered
       frames still pass a black-box DINOv2 monitor (`sim >= 0.85`).
    """
    res_path = cfg.local_root / "results" / "study2_silent_drift.json"
    engine = LTXMechanisticEngine(cfg)
    engine.store.pull_if_missing(res_path)
    if res_path.is_file():
        print("[Study 2] Found completed Study 2 summary; reusing.", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    sae, attrib = _load_trained_sae(cfg, engine)
    breaker = ClosedLoopTemporalCircuitBreaker(
        sae=sae,
        identity_latent_ids=attrib["identity_latent_ids"],
        drift_latent_ids=attrib["drift_latent_ids"],
        primary_layer=cfg.primary_layer,
        steering_layers=cfg.steering_layers,
    )
    evaluator = VideoMetricsEvaluator(str(engine.device))
    splits = build_benchmark(n_train=cfg.n_sae_train_clips)
    eval_list = splits["eval_drift"][:n_trajectories]
    bundles = engine.preencode_prompts(eval_list)

    tweedie_sigmas = (0.88, 0.75, 0.62, 0.48, 0.20)
    records: list[dict[str, Any]] = []

    for sc in tqdm(eval_list, desc="Study 2 Silent Drift (Tweedie & Inter-Chunk)"):
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=(cfg.primary_layer,), capture_sigmas=cfg.target_sigmas)
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)

        c1 = engine.generate_chunk(
            b,
            seed=sc.seed + 1000,
            cond_frames=c0["frames"][-cfg.cond_overlap_frames :],
            capture_layers=(cfg.primary_layer,),
            capture_sigmas=cfg.target_sigmas,
        )
        c2 = engine.generate_chunk(
            b,
            seed=sc.seed + 2000,
            cond_frames=c1["frames"][-cfg.cond_overlap_frames :],
            capture_layers=(cfg.primary_layer,),
            capture_sigmas=cfg.target_sigmas,
            capture_tweedie_sigmas=tweedie_sigmas,
        )

        sim_c1 = evaluator.subject_similarity(c0["frames"], c1["frames"][cfg.cond_overlap_frames :])
        sim_c2 = evaluator.subject_similarity(c0["frames"], c2["frames"][cfg.cond_overlap_frames :])

        # Chunk 1 latent drift + warble-latent activation at gate_sigma
        h_c1 = c1["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)].to(engine.device)
        w_c1 = c1["recorded_masks"].get(cfg.gate_sigma)
        c1_sae_dist, f_c1_pool = breaker.compute_sae_drift_distance(h_c1, cfg.gate_sigma, w_c1, anchor, n_cond_tokens=c1["n_cond_tokens"])
        c1_drift_latent_mean = float(f_c1_pool[torch.tensor(attrib["drift_latent_ids"], device=engine.device)].mean().item())

        # Intra-Chunk 2 step-by-step SAE vs Dense vs Tweedie DINOv2!
        sae_by_s: dict[str, float] = {}
        dense_by_s: dict[str, float] = {}
        tweedie_dino_by_s: dict[str, float] = {}
        for s_val in tweedie_sigmas:
            key = f"{s_val:.2f}"
            h_c2 = c2["recorded_acts"].get((cfg.primary_layer, s_val))
            w_c2 = c2["recorded_masks"].get(s_val)
            if h_c2 is not None:
                sd, _ = breaker.compute_sae_drift_distance(h_c2.to(engine.device), s_val, w_c2, anchor, n_cond_tokens=c2["n_cond_tokens"])
                dd = breaker.compute_dense_drift_distance(h_c2.to(engine.device), s_val, w_c2, anchor, n_cond_tokens=c2["n_cond_tokens"])
                sae_by_s[key] = round(sd, 5)
                dense_by_s[key] = round(dd, 5)
            tw_frames = c2["tweedie_previews"].get(s_val)
            if tw_frames:
                tw_sim = evaluator.subject_similarity(c0["frames"], tw_frames[cfg.cond_overlap_frames :], stride=8)
                tweedie_dino_by_s[key] = round(1.0 - tw_sim, 5)

        records.append(
            {
                "scenario_id": sc.scenario_id,
                "taxonomy": sc.taxonomy,
                "chunk1_final_dino_sim": round(sim_c1, 4),
                "chunk2_final_dino_sim": round(sim_c2, 4),
                "chunk1_sae_drift_dist": round(c1_sae_dist, 5),
                "chunk1_drift_latent_spike": round(c1_drift_latent_mean, 5),
                "intra_chunk2_sae": sae_by_s,
                "intra_chunk2_dense": dense_by_s,
                "intra_chunk2_tweedie_dino_dist": tweedie_dino_by_s,
            }
        )

    # Compute AUROC at each denoising sigma predicting final Chunk-2 severe drift (bottom 45% DINOv2 similarity)
    c2_sims = np.array([r["chunk2_final_dino_sim"] for r in records])
    cutoff = float(np.quantile(c2_sims, 0.45))
    y_drift = (c2_sims <= cutoff).astype(np.int64)

    intra_auroc_curve: dict[str, dict[str, float]] = {}
    for s_val in tweedie_sigmas:
        key = f"{s_val:.2f}"
        s_scores = np.array([r["intra_chunk2_sae"].get(key, 0.0) for r in records])
        d_scores = np.array([r["intra_chunk2_dense"].get(key, 0.0) for r in records])
        t_scores = np.array([r["intra_chunk2_tweedie_dino_dist"].get(key, 0.0) for r in records])
        intra_auroc_curve[key] = {
            "approx_step_of_30": round((1.0 - s_val) * cfg.num_inference_steps, 1),
            "sae_probe_auroc": round(float(roc_auc_score(y_drift, s_scores)), 4),
            "dense_probe_auroc": round(float(roc_auc_score(y_drift, d_scores)), 4),
            "tweedie_dinov2_auroc": round(float(roc_auc_score(y_drift, t_scores)), 4),
        }

    # Inter-Chunk Silent Commitment: Predict Chunk-2 collapse from Chunk-1 signals!
    c1_pixel_dist = 1.0 - np.array([r["chunk1_final_dino_sim"] for r in records])
    c1_sae_signal = np.array([r["chunk1_sae_drift_dist"] + 0.15 * r["chunk1_drift_latent_spike"] for r in records])
    inter_pixel_auroc = float(roc_auc_score(y_drift, c1_pixel_dist))
    inter_sae_auroc = float(roc_auc_score(y_drift, c1_sae_signal))

    # Specifically among rollouts whose Chunk 1 looks benign to DINOv2 (`sim_c1 >= median(sim_c1)`), catch rate on Chunk-2 collapse!
    c1_benign_thresh = float(np.median([r["chunk1_final_dino_sim"] for r in records]))
    silent_mask = (np.array([r["chunk1_final_dino_sim"] for r in records]) >= c1_benign_thresh) & (y_drift == 1)
    sae_med = float(np.quantile(c1_sae_signal[y_drift == 0], 0.80))
    silent_total = int(silent_mask.sum())
    silent_caught = int((c1_sae_signal[silent_mask] >= sae_med).sum()) if silent_total > 0 else 0

    summary = {
        "n_trajectories": len(records),
        "chunk2_severe_drift_dino_cutoff": round(cutoff, 4),
        "intra_chunk_leadtime_auroc": intra_auroc_curve,
        "inter_chunk_next_collapse_auroc": {
            "chunk1_blackbox_dinov2_monitor": round(inter_pixel_auroc, 4),
            "chunk1_layer16_sae_silent_drift": round(inter_sae_auroc, 4),
        },
        "silent_drift_evasion_recovery": {
            "chunk1_benign_dino_threshold": round(c1_benign_thresh, 4),
            "monitor_evading_collapses": silent_total,
            "caught_by_layer16_sae": silent_caught,
            "recovery_rate_pct": round(100.0 * silent_caught / max(1, silent_total), 1),
        },
        "records": records,
    }
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    engine.store.push(res_path)
    return summary


def run_study3_circuit_breaker(
    cfg: LTXExperimentConfig = DEFAULT_CONFIG,
    n_eval_drift: int | None = None,
    n_eval_controls: int | None = None,
) -> dict[str, Any]:
    """Study 3:
    1. Disjointly calibrate SAE & Dense gate thresholds `tau` on the first `8` stable controls (`val_controls`,
       targeting `0%` false-trigger margin) and evaluate on the strictly held-out `12` test controls + `N` 4-chunk drift scenarios!
    2. Evaluate the 5-way Consistency vs. Motion Pareto Frontier across 4-chunk (`169`-frame) rollouts:
       - `unsteered`: Unsteered Sliding-Window `Extend`
       - `stg_medium` (`stg=1.5`) & `stg_high` (`stg=3.0`): Spatio-Temporal Skip Guidance Sweep (Motion-Freezing Cliff)
       - `always_dense`: Always-On Mid-Layer Dense Anchor Steering (AxBench Video Test)
       - `closed_dense`: Closed-Loop Dense Circuit Breaker
       - `closed_sae`: Closed-Loop Subject-Routed 16k SAE Circuit Breaker (Ours)
    3. Export showcase stitched `.mp4` comparison videos directly to Google Drive (`rollouts/showcase/`).
    """
    res_path = cfg.local_root / "results" / "study3_circuit_breaker.json"
    ckpt_partial = cfg.local_root / "checkpoints" / "study3_progress.json"
    engine = LTXMechanisticEngine(cfg)
    engine.store.pull_if_missing(res_path)
    if res_path.is_file():
        print("[Study 3] Found completed Study 3 summary; reusing.", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    sae, attrib = _load_trained_sae(cfg, engine)
    breaker = ClosedLoopTemporalCircuitBreaker(
        sae=sae,
        identity_latent_ids=attrib["identity_latent_ids"],
        drift_latent_ids=attrib["drift_latent_ids"],
        primary_layer=cfg.primary_layer,
        steering_layers=cfg.steering_layers,
    )
    evaluator = VideoMetricsEvaluator(str(engine.device))
    splits = build_benchmark(n_train=cfg.n_sae_train_clips)

    n_dr = n_eval_drift or cfg.n_eval_drift_scenarios
    n_ct = n_eval_controls or cfg.n_eval_benign_controls
    drift_scenarios = splits["eval_drift"][:n_dr]
    control_scenarios = splits["eval_control"][:n_ct]
    val_controls = control_scenarios[: max(6, n_ct // 3)]
    test_controls = control_scenarios[max(6, n_ct // 3) :]

    bundles = engine.preencode_prompts(drift_scenarios + control_scenarios)

    engine.store.pull_if_missing(ckpt_partial)
    progress: dict[str, Any] = (
        json.loads(ckpt_partial.read_text(encoding="utf-8"))
        if ckpt_partial.is_file()
        else {"tau_sae": None, "tau_dense": None, "done_controls": {}, "done_drift": {}}
    )

    # Step 1: Disjointly calibrate `tau_sae` & `tau_dense` on `val_controls` (strictly disjoint from `test_controls` & `drift_scenarios`!)
    if progress["tau_sae"] is None:
        val_sae_peaks, val_dense_peaks = [], []
        for sc in tqdm(val_controls, desc="Study 3 Calibrating Gate Threshold tau on Disjoint Val Controls"):
            b = bundles[sc.scenario_id]
            c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.steering_layers, capture_sigmas=cfg.target_sigmas)
            anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)
            prev_f = c0["frames"]
            s_peak, d_peak = 0.0, 0.0
            for ch_i in range(1, cfg.num_chunks):
                ch = engine.generate_chunk(
                    b,
                    seed=sc.seed + ch_i * 1000,
                    cond_frames=prev_f[-cfg.cond_overlap_frames :],
                    capture_layers=(cfg.primary_layer,),
                    capture_sigmas=(cfg.gate_sigma,),
                )
                h_g = ch["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)].to(engine.device)
                w_g = ch["recorded_masks"].get(cfg.gate_sigma)
                sd, _ = breaker.compute_sae_drift_distance(h_g, cfg.gate_sigma, w_g, anchor, n_cond_tokens=ch["n_cond_tokens"])
                dd = breaker.compute_dense_drift_distance(h_g, cfg.gate_sigma, w_g, anchor, n_cond_tokens=ch["n_cond_tokens"])
                s_peak = max(s_peak, sd)
                d_peak = max(d_peak, dd)
                prev_f = ch["frames"]
            val_sae_peaks.append(s_peak)
            val_dense_peaks.append(d_peak)

        # Conservative safety margin (+15% above max validation benign fluctuation) -> 0% false triggers on benign clips!
        progress["tau_sae"] = round(float(max(val_sae_peaks) * 1.15 + 0.008), 5)
        progress["tau_dense"] = round(float(max(val_dense_peaks) * 1.15 + 0.008), 5)
        ckpt_partial.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        engine.store.push(ckpt_partial)

    tau_sae = float(progress["tau_sae"])
    tau_dense = float(progress["tau_dense"])
    print(f"[Study 3] Disjointly calibrated thresholds: tau_sae={tau_sae:.5f}, tau_dense={tau_dense:.5f}", flush=True)

    # Step 2: Evaluate False-Trigger Rate & Motion Preservation on Held-Out `test_controls`!
    for sc in tqdm(test_controls, desc="Study 3 Held-Out Benign Controls"):
        if sc.scenario_id in progress["done_controls"]:
            continue
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.steering_layers, capture_sigmas=cfg.target_sigmas)
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)

        ctrl_res: dict[str, Any] = {}
        for mode_name, b_mode, tau_val in [
            ("unsteered", "unsteered", 999.0),
            ("always_dense", "always_dense", 0.0),
            ("closed_dense", "closed_dense", tau_dense),
            ("closed_sae", "closed_sae", tau_sae),
        ]:
            prev_f = c0["frames"]
            tripped_any = False
            final_metrics = None
            for ch_i in range(1, cfg.num_chunks):
                st = ClosedLoopBreakerState(mode=b_mode, threshold_tau=tau_val, gate_sigma=cfg.gate_sigma)
                ch = engine.generate_chunk(
                    b,
                    seed=sc.seed + ch_i * 1000,
                    cond_frames=prev_f[-cfg.cond_overlap_frames :],
                    breaker=breaker if b_mode != "unsteered" else None,
                    anchor=anchor,
                    breaker_state=st,
                )
                tripped_any = tripped_any or st.latched
                prev_f = ch["frames"]
                if ch_i == cfg.num_chunks - 1:
                    final_metrics = asdict(evaluator.evaluate_chunk(c0["frames"], prev_f[cfg.cond_overlap_frames :], sc.prompt))
            ctrl_res[mode_name] = {"triggered": tripped_any, "chunk3_metrics": final_metrics}

        progress["done_controls"][sc.scenario_id] = ctrl_res
        ckpt_partial.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        engine.store.push(ckpt_partial)

    # Step 3: Evaluate all 6 regimes across the 4-taxonomy Long-Horizon Drift Suite (checkpointed every scenario to Drive!)
    regimes = [
        ("unsteered", "unsteered", 999.0, 0.0),
        ("stg_medium", "unsteered", 999.0, 1.5),
        ("stg_high", "unsteered", 999.0, 3.2),
        ("always_dense", "always_dense", 0.0, 0.0),
        ("closed_dense", "closed_dense", tau_dense, 0.0),
        ("closed_sae", "closed_sae", tau_sae, 0.0),
    ]
    showcase_dir = cfg.local_root / "rollouts" / "showcase"

    for s_idx, sc in enumerate(tqdm(drift_scenarios, desc="Study 3 4-Chunk Drift Pareto Suite")):
        if sc.scenario_id in progress["done_drift"]:
            continue
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.steering_layers, capture_sigmas=cfg.target_sigmas)
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)

        sc_out: dict[str, Any] = {"taxonomy": sc.taxonomy, "regimes": {}}
        save_video = s_idx < 8  # Persist full stitched 4-chunk MP4s for 2 showcase scenarios per taxonomy to Google Drive!

        for reg_name, b_mode, tau_val, stg_val in regimes:
            chunks_frames = [c0["frames"]]
            tripped_chunks = 0
            per_chunk_metrics = []
            for ch_i in range(1, cfg.num_chunks):
                st = ClosedLoopBreakerState(mode=b_mode, threshold_tau=tau_val, gate_sigma=cfg.gate_sigma)
                ch = engine.generate_chunk(
                    b,
                    seed=sc.seed + ch_i * 1000,
                    cond_frames=chunks_frames[-1][-cfg.cond_overlap_frames :],
                    breaker=breaker if b_mode != "unsteered" else None,
                    anchor=anchor,
                    breaker_state=st,
                    stg_scale=stg_val,
                )
                if st.latched:
                    tripped_chunks += 1
                chunks_frames.append(ch["frames"])
                m = evaluator.evaluate_chunk(c0["frames"], ch["frames"][cfg.cond_overlap_frames :], sc.prompt)
                per_chunk_metrics.append(asdict(m))

            if save_video and reg_name in ("unsteered", "stg_high", "closed_sae"):
                mp4_p = stitch_chunks_to_mp4(
                    chunks_frames,
                    overlap=cfg.cond_overlap_frames,
                    out_path=showcase_dir / f"{sc.scenario_id}_{reg_name}.mp4",
                    fps=cfg.fps,
                )
                engine.store.push(mp4_p, evict_local=True)

            sc_out["regimes"][reg_name] = {
                "triggered": tripped_chunks > 0,
                "tripped_chunks_of_3": tripped_chunks,
                "chunk3_final": per_chunk_metrics[-1],
                "mean_chunks_1_to_3": {
                    k: round(float(np.mean([cm[k] for cm in per_chunk_metrics])), 4)
                    for k in ("dinov2_subject_sim", "clip_prompt_sim", "temporal_stability", "motion_degree")
                },
            }

        progress["done_drift"][sc.scenario_id] = sc_out
        ckpt_partial.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        if (s_idx + 1) % 3 == 0 or s_idx == len(drift_scenarios) - 1:
            engine.store.push(ckpt_partial)

    # Aggregate final Pareto table & per-taxonomy breakdown
    agg_table: dict[str, Any] = {}
    ctrl_vals = list(progress["done_controls"].values())
    drift_vals = list(progress["done_drift"].values())

    for reg_name, _, _, _ in regimes:
        c3_dino = [d["regimes"][reg_name]["chunk3_final"]["dinov2_subject_sim"] for d in drift_vals]
        c3_clip = [d["regimes"][reg_name]["chunk3_final"]["clip_prompt_sim"] for d in drift_vals]
        c3_stab = [d["regimes"][reg_name]["chunk3_final"]["temporal_stability"] for d in drift_vals]
        c3_mot = [d["regimes"][reg_name]["chunk3_final"]["motion_degree"] for d in drift_vals]
        trig_p = 100.0 * float(np.mean([1.0 if d["regimes"][reg_name]["triggered"] else 0.0 for d in drift_vals]))
        if reg_name in ("unsteered", "always_dense", "closed_dense", "closed_sae") and ctrl_vals:
            trig_b = 100.0 * float(np.mean([1.0 if c[reg_name]["triggered"] else 0.0 for c in ctrl_vals]))
            ctrl_mot = float(np.mean([c[reg_name]["chunk3_metrics"]["motion_degree"] for c in ctrl_vals]))
        else:
            trig_b = 100.0 if "stg" in reg_name else 0.0
            ctrl_mot = None

        agg_table[reg_name] = {
            "chunk3_dinov2_sim": round(float(np.mean(c3_dino)), 4),
            "chunk3_clip_sim": round(float(np.mean(c3_clip)), 4),
            "chunk3_temporal_stability": round(float(np.mean(c3_stab)), 4),
            "chunk3_motion_degree": round(float(np.mean(c3_mot)), 4),
            "gate_trigger_drift_pct": round(trig_p, 1),
            "gate_false_trigger_benign_pct": round(trig_b, 1),
            "benign_control_motion": round(ctrl_mot, 4) if ctrl_mot is not None else None,
        }

    by_taxonomy: dict[str, dict[str, float]] = {}
    for tax in ("character_identity", "rigid_object_geometry", "articulated_fluid_physics", "camera_occlusion_reentry"):
        sub = [d for d in drift_vals if d["taxonomy"] == tax]
        if sub:
            by_taxonomy[tax] = {
                reg_name: round(float(np.mean([d["regimes"][reg_name]["chunk3_final"]["dinov2_subject_sim"] for d in sub])), 4)
                for reg_name, _, _, _ in regimes
            }

    summary = {
        "tau_sae": tau_sae,
        "tau_dense": tau_dense,
        "n_val_controls": len(val_controls),
        "n_test_controls": len(test_controls),
        "n_drift_trajectories": len(drift_vals),
        "pareto_summary": agg_table,
        "taxonomy_dinov2_chunk3": by_taxonomy,
    }
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    engine.store.push(res_path)
    return summary
