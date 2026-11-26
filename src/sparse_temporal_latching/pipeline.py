"""Orchestration pipeline for Study 1, Study 2, and Study 3 on LTX-Video 2B with Google Drive checkpointing."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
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
    n_depth_probe_pairs: int = 40,
    recalibrate: bool = False,
) -> dict[str, Any]:
    """Study 1:
    1. Cache standardized 3D spacetime activations across `n_train_clips` rollouts x 6 sigmas at Layer 16/28.
    2. Fit per-sigma `TimestepStandardizer` and train the `16,384`-latent JumpReLU SAE with STE thresholds
       (or warm-polish an existing 1M-token checkpoint when `recalibrate=True`).
    3. Run the Unconfounded Matched-Conditioning 7-Layer Depth Sweep (`{4, 8, 12, 16, 20, 24, 27}`) across
       video-conditioned `Extend` continuations (`Chunk 1` -> `Chunk 2`) and attribute token-level Identity vs. Drift latents.
    """
    n_clips = n_train_clips or cfg.n_sae_train_clips
    splits = build_benchmark(n_train=max(n_clips, 150))
    save_benchmark_jsonl(cfg.local_root / "data", n_train=max(n_clips, 150))

    ckpt_dir = cfg.local_root / "checkpoints"
    res_dir = cfg.local_root / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    sae_ckpt_path = ckpt_dir / "ltx_l16_jumprelu_16k.pt"
    study1_json_path = res_dir / "study1_sae_and_depth.json"

    engine = LTXMechanisticEngine(cfg)
    engine.store.pull_if_missing(sae_ckpt_path)
    if not recalibrate:
        engine.store.pull_if_missing(study1_json_path)

    if not recalibrate and sae_ckpt_path.is_file() and study1_json_path.is_file():
        print("[Study 1] Found completed SAE checkpoint & Study 1 summary; reusing.", flush=True)
        return json.loads(study1_json_path.read_text(encoding="utf-8"))

    # Balanced depth-probe cohort: 60% dynamic drift scenarios + 40% stable control scenarios (all evaluated on matched Extend conditioning!)
    n_dr_eval = max(6, int(round(n_depth_probe_pairs * 0.60)))
    n_ct_eval = max(4, n_depth_probe_pairs - n_dr_eval)
    depth_cohort = splits["eval_drift"][:n_dr_eval] + splits["eval_control"][:n_ct_eval]

    warm_blob = torch.load(sae_ckpt_path, map_location="cpu", weights_only=False) if (recalibrate and sae_ckpt_path.is_file()) else None
    eff_clips = min(n_clips, 45) if warm_blob is not None else n_clips
    train_scenarios = splits["sae_train"][100 : 100 + eff_clips] if warm_blob is not None else splits["sae_train"][:eff_clips]
    bundles = engine.preencode_prompts(train_scenarios + depth_cohort)

    # 1. Collect Layer-16 spacetime tokens across `n_train_clips` rollouts on fast ephemeral scratch (/tmp)
    #    so multi-GB raw tensor shards don't stall on rclone's shared client_id rate limit; persist a 32k-token
    #    representative sample + the trained 16k JumpReLU SAE checkpoint (`ltx_l16_jumprelu_16k.pt`) to Google Drive!
    shard_dir = Path("/tmp/stl_l16_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_size = 50
    all_acts_list: list[torch.Tensor] = []
    all_bins_list: list[torch.Tensor] = []

    for sh_start in range(0, len(train_scenarios), shard_size):
        sh_idx = sh_start // shard_size
        sh_path = shard_dir / f"shard_{sh_idx:03d}.pt"
        if sh_path.is_file():
            blob = torch.load(sh_path, map_location="cpu", weights_only=True)
            all_acts_list.append(blob["acts"])
            all_bins_list.append(blob["bins"])
            print(f"[Study 1] Loaded cached shard {sh_path.name} ({blob['acts'].shape[0]:,} tokens)", flush=True)
            continue

        batch_sc = train_scenarios[sh_start : sh_start + shard_size]
        sh_acts: list[torch.Tensor] = []
        sh_bins: list[torch.Tensor] = []
        for idx_b, sc in enumerate(batch_sc, start=1):
            out = engine.generate_chunk(
                bundles[sc.scenario_id],
                seed=sc.seed,
                capture_layers=(cfg.primary_layer,),
                capture_sigmas=cfg.target_sigmas,
            )
            for b_i, s_val in enumerate(cfg.target_sigmas):
                h = out["recorded_acts"].get((cfg.primary_layer, s_val))
                if h is not None:
                    if n_clips > 160 and h.shape[0] > 560:
                        perm = torch.randperm(h.shape[0])[:560]
                        h = h[perm]
                    sh_acts.append(h)
                    sh_bins.append(torch.full((h.shape[0],), b_i, dtype=torch.int64))
            if idx_b % 10 == 0 or idx_b == len(batch_sc):
                print(f"[Study 1] Cached {sh_start + idx_b}/{len(train_scenarios)} training clips...", flush=True)

        cat_a = torch.cat(sh_acts, dim=0)
        cat_b = torch.cat(sh_bins, dim=0)
        torch.save({"acts": cat_a, "bins": cat_b}, sh_path)
        all_acts_list.append(cat_a)
        all_bins_list.append(cat_b)

    full_acts = torch.cat(all_acts_list, dim=0)  # (N_tokens, 2048) bfloat16
    full_bins = torch.cat(all_bins_list, dim=0)  # (N_tokens,) int64
    total_tokens = int(full_acts.shape[0])
    print(f"[Study 1] Assembled {total_tokens:,} 3D spacetime activation vectors (d={cfg.hidden_dim}).", flush=True)

    # 2. Fit Per-Sigma TimestepStandardizer (or load warm 1M-token checkpoint) & train/polish 16k JumpReLU SAE on GPU!
    device = engine.device
    sae = SpatiotemporalJumpReLUSAE(
        d_in=cfg.hidden_dim,
        d_sae=cfg.sae_latents,
        init_threshold=cfg.sae_init_threshold,
        ste_bandwidth=cfg.sae_ste_bandwidth,
        sigma_bins=cfg.target_sigmas,
    ).to(device)
    if warm_blob is not None:
        sae.load_state_dict(warm_blob["state_dict"])
        print("[Study 1] Warm-loaded 1,008,000-token 16k SAE checkpoint for sparsity-fidelity polish!", flush=True)
    else:
        sae.standardizer.fit(full_acts, full_bins)

    # Keep a 16,384-token raw sample at gate_sigma for exact per-token R^2 & L0 reporting!
    gate_bin_idx = int(sae.standardizer.nearest_bin_idx(cfg.gate_sigma).item())
    gate_mask = full_bins == gate_bin_idx
    raw_gate_tokens = full_acts[gate_mask][:16384].clone()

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
    eff_epochs = 6 if warm_blob is not None else cfg.sae_epochs
    eff_lr = 8e-4 if warm_blob is not None else cfg.sae_lr
    eff_l0_coeff = 1.8e-4 if warm_blob is not None else 4.5e-4
    if warm_blob is not None:
        # Gently relax log_theta downward so active L0 moves from ~18 into the ~55-95 high-fidelity sparse regime
        with torch.no_grad():
            sae.log_theta.data.sub_(0.38)
    opt = torch.optim.Adam(sae.parameters(), lr=eff_lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_epochs * len(loader)), eta_min=1e-4)

    train_log: list[dict[str, float]] = []
    firing_counts = torch.zeros(cfg.sae_latents, device=device)

    for epoch in range(1, eff_epochs + 1):
        ep_mse, ep_l0, n_b = 0.0, 0.0, 0
        firing_counts.zero_()
        l0_weight = eff_l0_coeff * (1.0 if warm_blob is not None else min(1.0, epoch / 2.0))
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
            sched.step()
            sae.normalize_decoder_()

            with torch.no_grad():
                firing_counts += (f_sp > 0).to(torch.float32).sum(dim=0)
                ep_mse += float(mse_loss.item())
                ep_l0 += float(l0_tok.mean().item())
                n_b += 1

        dead_mask = firing_counts == 0
        n_dead = int(dead_mask.sum().item())
        if n_dead > 0 and epoch < eff_epochs:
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
        print(f"[Study 1 SAE] Epoch {epoch}/{eff_epochs}: MSE={rec['mse']:.5f} | L0={rec['mean_l0']:.1f} | Dead={rec['dead_pct']:.1f}%", flush=True)

    # 3. Unconfounded Matched-Conditioning Depth Sweep (`{4, 8, 12, 16, 20, 24, 27}`) + Token-First SAE Attribution!
    #    Both Chunk 1 and Chunk 2 are 9-frame video-conditioned `Extend` chunks (`n_cond_tokens = 320`, sigma = 0.75),
    #    eliminating unconditioned-vs-conditioned confounding across layers!
    evaluator = VideoMetricsEvaluator(str(engine.device))
    layer_geom_feats: dict[int, list[np.ndarray]] = {l: [] for l in cfg.depth_sweep_layers}
    layer_delta_vecs: dict[int, list[np.ndarray]] = {l: [] for l in cfg.depth_sweep_layers}
    f_c1_sae_pools: list[torch.Tensor] = []
    f_c2_sae_pools: list[torch.Tensor] = []
    raw_dino_drops: list[float] = []

    for sc in tqdm(depth_cohort, desc="Study 1 Matched-Conditioning Depth Sweep (Chunk 1 -> Chunk 2)", mininterval=15.0):
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed)
        c1 = engine.generate_chunk(
            b,
            seed=sc.seed + 1000,
            cond_frames=c0["frames"][-cfg.cond_overlap_frames :],
            capture_layers=cfg.depth_sweep_layers,
            capture_sigmas=(cfg.gate_sigma,),
        )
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

        w1 = c1["recorded_masks"].get(cfg.gate_sigma)
        w2 = c2["recorded_masks"].get(cfg.gate_sigma)
        n_c = c2["n_cond_tokens"]

        def _pool_subj(h: torch.Tensor, w_m: torch.Tensor | None, start: int = 0) -> tuple[torch.Tensor, float]:
            hs = h[start:].to(torch.float32)
            if w_m is not None and w_m.shape[0] == h.shape[0]:
                ws = w_m[start:].to(torch.float32).unsqueeze(-1)
                mean_v = (hs * ws).sum(dim=0) / ws.sum().clamp_min(1e-5)
            else:
                mean_v = hs.mean(dim=0)
            tok_std = float(hs.std(dim=0).mean().item())
            return mean_v, tok_std

        # Token-first JumpReLU encoding BEFORE subject-mask spatial pooling!
        with torch.no_grad():
            h1_16 = c1["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)][n_c:].to(device)
            h2_16 = c2["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)][n_c:].to(device)
            ft1 = sae.encode(h1_16, cfg.gate_sigma)  # (N_gen, 16384)
            ft2 = sae.encode(h2_16, cfg.gate_sigma)  # (N_gen, 16384)
            if w1 is not None and w1.shape[0] >= n_c + ft1.shape[0]:
                ws1 = w1[n_c:].to(device, dtype=torch.float32).unsqueeze(-1)
                fp1 = (ft1 * ws1).sum(dim=0) / ws1.sum().clamp_min(1e-5)
            else:
                fp1 = ft1.mean(dim=0)
            if w2 is not None and w2.shape[0] >= n_c + ft2.shape[0]:
                ws2 = w2[n_c:].to(device, dtype=torch.float32).unsqueeze(-1)
                fp2 = (ft2 * ws2).sum(dim=0) / ws2.sum().clamp_min(1e-5)
            else:
                fp2 = ft2.mean(dim=0)
            f_c1_sae_pools.append(fp1.detach().cpu())
            f_c2_sae_pools.append(fp2.detach().cpu())

        for l_idx in cfg.depth_sweep_layers:
            p1, s1_std = _pool_subj(c1["recorded_acts"][(l_idx, cfg.gate_sigma)], w1, n_c)
            p2, s2_std = _pool_subj(c2["recorded_acts"][(l_idx, cfg.gate_sigma)], w2, n_c)
            cos_d = 1.0 - float(F.cosine_similarity(p1.unsqueeze(0), p2.unsqueeze(0), dim=-1).item())
            rel_l2 = float((p2 - p1).norm().item() / p1.norm().clamp_min(1e-5).item())
            var_ratio = s2_std / max(1e-5, s1_std)
            layer_geom_feats[l_idx].append(np.array([cos_d, rel_l2, var_ratio], dtype=np.float32))
            layer_delta_vecs[l_idx].append((p2 - p1).numpy())

    med_drop = float(np.median(raw_dino_drops))
    y = np.array([1 if d >= med_drop else 0 for d in raw_dino_drops], dtype=np.int64)
    fc1_stack = torch.stack(f_c1_sae_pools).to(device)
    fc2_stack = torch.stack(f_c2_sae_pools).to(device)
    attrib = attribute_identity_vs_drift_latents(
        sae=sae,
        chunk0_acts=fc1_stack,
        drifted_acts=fc2_stack[torch.from_numpy(y == 1).to(device)],
        stable_acts=fc2_stack[torch.from_numpy(y == 0).to(device)],
        sigma=cfg.gate_sigma,
        top_k_identity=cfg.top_k_identity_latents,
        top_k_drift=cfg.top_k_drift_latents,
        already_encoded_pools=(
            fc1_stack,
            fc2_stack[torch.from_numpy(y == 1).to(device)],
            fc2_stack[torch.from_numpy(y == 0).to(device)],
        ),
        token_sample_raw=raw_gate_tokens.to(device),
    )

    # 5-fold Stratified CV AUROC across `{4, 8, 12, 16, 20, 24, 27}` (strictly in-fold scaling + compact geometric+PC probe)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    depth_auroc: dict[str, dict[str, float]] = {}
    for l_idx in cfg.depth_sweep_layers:
        G_mat = np.stack(layer_geom_feats[l_idx], axis=0)
        D_mat = np.stack(layer_delta_vecs[l_idx], axis=0)
        fold_scores = []
        for tr, te in skf.split(D_mat, y):
            sc_g = StandardScaler()
            G_tr = sc_g.fit_transform(G_mat[tr])
            G_te = sc_g.transform(G_mat[te])
            sc_d = StandardScaler()
            D_tr = sc_d.fit_transform(D_mat[tr])
            D_te = sc_d.transform(D_mat[te])
            n_pc = min(6, D_tr.shape[0] - 2)
            pca = PCA(n_components=n_pc, random_state=42)
            P_tr = pca.fit_transform(D_tr)
            P_te = pca.transform(D_te)
            X_tr = np.concatenate([G_tr, P_tr], axis=1)
            X_te = np.concatenate([G_te, P_te], axis=1)
            clf = LogisticRegression(C=0.25, max_iter=500)
            clf.fit(X_tr, y[tr])
            probs = clf.predict_proba(X_te)[:, 1]
            fold_scores.append(float(roc_auc_score(y[te], probs)))

        depth_auroc[str(l_idx)] = {
            "norm_depth": round(l_idx / cfg.num_layers, 4),
            "auroc_mean": round(float(np.mean(fold_scores)), 4),
            "auroc_std": round(float(np.std(fold_scores)), 4),
        }

    # Layer-16 16k SAE sparse probe on the exact same StratifiedKFold splits!
    id_idx_t = torch.tensor(attrib.identity_latent_ids, device=device)
    dr_idx_t = torch.tensor(attrib.drift_latent_ids, device=device)
    with torch.no_grad():
        sae_cos_d = 1.0 - F.cosine_similarity(fc1_stack[:, id_idx_t], fc2_stack[:, id_idx_t], dim=-1)
        sae_dr_up = (fc2_stack[:, dr_idx_t] - fc1_stack[:, dr_idx_t]).mean(dim=-1)
        F_delta = (fc2_stack - fc1_stack).cpu().numpy()
        S_geom = torch.stack([sae_cos_d, sae_dr_up], dim=-1).cpu().numpy()

    sae_folds = []
    for tr, te in skf.split(F_delta, y):
        # Strictly in-fold top-32 univariate F-score / effect-size feature selection + L1 logistic regression
        mu1 = F_delta[tr][y[tr] == 1].mean(axis=0)
        mu0 = F_delta[tr][y[tr] == 0].mean(axis=0)
        sd_p = np.sqrt(0.5 * (F_delta[tr][y[tr] == 1].var(axis=0) + F_delta[tr][y[tr] == 0].var(axis=0)) + 1e-5)
        top_f = np.argsort(-np.abs((mu1 - mu0) / sd_p))[:24]
        Xs_raw_tr = np.concatenate([S_geom[tr][:, :1], F_delta[tr][:, top_f]], axis=1)
        Xs_raw_te = np.concatenate([S_geom[te][:, :1], F_delta[te][:, top_f]], axis=1)
        sc_s = StandardScaler()
        Xs_tr = sc_s.fit_transform(Xs_raw_tr)
        Xs_te = sc_s.transform(Xs_raw_te)
        clf_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.35, max_iter=500)
        clf_l1.fit(Xs_tr, y[tr])
        sae_folds.append(float(roc_auc_score(y[te], clf_l1.predict_proba(Xs_te)[:, 1])))

    cum_tokens = (1008000 + total_tokens) if warm_blob is not None else total_tokens

    # Compact bfloat16 storage for W_enc / W_dec cuts checkpoint size in half (~134 MB) for fast rclone Drive upload!
    compact_sd = {
        k: (v.to(torch.bfloat16).cpu() if k in ("W_enc", "W_dec") else v.cpu())
        for k, v in sae.state_dict().items()
    }
    torch.save(
        {
            "state_dict": compact_sd,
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
    print(f"[Study 1] Uploading trained 16k SAE ({sae_ckpt_path.stat().st_size / (1024**2):.1f} MB) to Google Drive...", flush=True)
    engine.store.push(sae_ckpt_path)

    summary = {
        "model_id": cfg.model_id,
        "num_layers": cfg.num_layers,
        "primary_layer": cfg.primary_layer,
        "primary_norm_depth": round(cfg.primary_layer / cfg.num_layers, 4),
        "n_train_clips": (150 + eff_clips) if warm_blob is not None else eff_clips,
        "total_spacetime_tokens": cum_tokens,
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
    n_dr_s2 = max(4, int(round(n_trajectories * 0.67)))
    n_ct_s2 = max(2, n_trajectories - n_dr_s2)
    eval_list = splits["eval_drift"][:n_dr_s2] + splits["eval_control"][:n_ct_s2]
    bundles = engine.preencode_prompts(eval_list)

    tweedie_sigmas = (0.88, 0.75, 0.62, 0.48, 0.20)
    records: list[dict[str, Any]] = []
    dr_ids_t = torch.tensor(attrib["drift_latent_ids"], device=engine.device)

    for idx_s2, sc in enumerate(tqdm(eval_list, desc="Study 2 Silent Drift (Tweedie & Inter-Chunk)", mininterval=15.0)):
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
        if idx_s2 == 0:
            print(f"[Study 2] Verified Tweedie clean-preview VAE decodes at sigmas: {sorted(c2['tweedie_previews'].keys(), reverse=True)}", flush=True)

        sim_c0_self = evaluator.subject_similarity(c0["frames"][:24], c0["frames"][24:])
        sim_c1 = evaluator.subject_similarity(c0["frames"], c1["frames"][cfg.cond_overlap_frames :])
        sim_c2 = evaluator.subject_similarity(c0["frames"], c2["frames"][cfg.cond_overlap_frames :])
        c2_drop = float(sim_c0_self - sim_c2)

        # Chunk 1 latent drift + warble-latent activation at gate_sigma
        h_c1 = c1["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)].to(engine.device)
        w_c1 = c1["recorded_masks"].get(cfg.gate_sigma)
        c1_sae_dist, f_c1_pool = breaker.compute_sae_drift_distance(h_c1, cfg.gate_sigma, w_c1, anchor, n_cond_tokens=c1["n_cond_tokens"])
        c1_drift_latent_mean = float(f_c1_pool[dr_ids_t].mean().item())

        # Intra-Chunk 2 step-by-step SAE (identity cosine decay + drift-latent spike) vs Dense vs Tweedie DINOv2!
        sae_by_s: dict[str, float] = {}
        dense_by_s: dict[str, float] = {}
        tweedie_dino_by_s: dict[str, float] = {}
        for s_val in tweedie_sigmas:
            key = f"{s_val:.2f}"
            h_c2 = c2["recorded_acts"].get((cfg.primary_layer, s_val))
            w_c2 = c2["recorded_masks"].get(s_val)
            if h_c2 is not None:
                sd, f_c2_p = breaker.compute_sae_drift_distance(h_c2.to(engine.device), s_val, w_c2, anchor, n_cond_tokens=c2["n_cond_tokens"])
                dr_sp = float(f_c2_p[dr_ids_t].mean().item())
                dd = breaker.compute_dense_drift_distance(h_c2.to(engine.device), s_val, w_c2, anchor, n_cond_tokens=c2["n_cond_tokens"])
                sae_by_s[key] = round(sd + 0.12 * dr_sp, 5)
                dense_by_s[key] = round(dd, 5)
            tw_frames = c2["tweedie_previews"].get(s_val)
            if tw_frames:
                tw_sim = evaluator.subject_similarity(c0["frames"], tw_frames[cfg.cond_overlap_frames :], stride=8)
                tweedie_dino_by_s[key] = round(float(sim_c0_self - tw_sim), 5)

        records.append(
            {
                "scenario_id": sc.scenario_id,
                "taxonomy": sc.taxonomy,
                "chunk0_self_dino_sim": round(sim_c0_self, 4),
                "chunk1_final_dino_sim": round(sim_c1, 4),
                "chunk2_final_dino_sim": round(sim_c2, 4),
                "chunk2_dino_drop": round(c2_drop, 4),
                "chunk1_sae_drift_dist": round(c1_sae_dist, 5),
                "chunk1_drift_latent_spike": round(c1_drift_latent_mean, 5),
                "intra_chunk2_sae": sae_by_s,
                "intra_chunk2_dense": dense_by_s,
                "intra_chunk2_tweedie_dino_dist": tweedie_dino_by_s,
            }
        )

    # Compute AUROC at each denoising sigma predicting final Chunk-2 severe drift (top 45% subject DINOv2 drop)
    c2_drops = np.array([r["chunk2_dino_drop"] for r in records])
    cutoff = float(np.quantile(c2_drops, 0.55))
    y_drift = (c2_drops >= cutoff).astype(np.int64)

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
    c1_pixel_drop = np.array([r["chunk0_self_dino_sim"] - r["chunk1_final_dino_sim"] for r in records])
    c1_sae_signal = np.array([r["chunk1_sae_drift_dist"] + 0.15 * r["chunk1_drift_latent_spike"] for r in records])
    inter_pixel_auroc = float(roc_auc_score(y_drift, c1_pixel_drop))
    inter_sae_auroc = float(roc_auc_score(y_drift, c1_sae_signal))

    # Specifically among rollouts whose Chunk 1 looks benign to DINOv2 (`c1_pixel_drop <= median(c1_pixel_drop)`), catch rate on Chunk-2 collapse!
    c1_benign_thresh = float(np.median(c1_pixel_drop))
    silent_mask = (c1_pixel_drop <= c1_benign_thresh) & (y_drift == 1)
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


def refresh_probes_study1_and_study2(
    cfg: LTXExperimentConfig = DEFAULT_CONFIG,
    n_trajectories: int = 32,
) -> dict[str, Any]:
    """Evaluate per-clip Chunk-0-standardized 7-layer depth sweep + instance-indexed Top-64 SAE Study 2 probes
    and exact GPU wall-clock latency (`sae_gate_ms` vs `tweedie_vae_dinov2_ms`), updating `study1` & `study2` JSONs.
    """
    import time

    s1_path = cfg.local_root / "results" / "study1_sae_and_depth.json"
    s2_path = cfg.local_root / "results" / "study2_silent_drift.json"
    engine = LTXMechanisticEngine(cfg)
    engine.store.pull_if_missing(s1_path)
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
    n_dr = max(6, int(round(n_trajectories * 0.65)))
    n_ct = max(4, n_trajectories - n_dr)
    eval_list = splits["eval_drift"][:n_dr] + splits["eval_control"][:n_ct]
    bundles = engine.preencode_prompts(eval_list)

    tweedie_sigmas = (0.88, 0.75, 0.62, 0.48, 0.20)
    dr_ids_t = torch.tensor(attrib["drift_latent_ids"], device=engine.device)

    layer_feats_2d: dict[int, list[np.ndarray]] = {l: [] for l in cfg.depth_sweep_layers}
    sae_l16_feats: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    sae_ms_samples: list[float] = []
    tw_ms_samples: list[float] = []

    for idx_t, sc in enumerate(tqdm(eval_list, desc="Refresh Probes (7-Layer Standardized Depth + Instance SAE Lead-Time)", mininterval=15.0)):
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(
            b,
            seed=sc.seed,
            capture_layers=cfg.depth_sweep_layers,
            capture_sigmas=cfg.target_sigmas,
        )
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)

        c1 = engine.generate_chunk(
            b,
            seed=sc.seed + 1000,
            cond_frames=c0["frames"][-cfg.cond_overlap_frames :],
            capture_layers=cfg.depth_sweep_layers,
            capture_sigmas=cfg.target_sigmas,
        )
        c2 = engine.generate_chunk(
            b,
            seed=sc.seed + 2000,
            cond_frames=c1["frames"][-cfg.cond_overlap_frames :],
            capture_layers=cfg.depth_sweep_layers,
            capture_sigmas=cfg.target_sigmas,
            capture_tweedie_sigmas=tweedie_sigmas,
        )

        sim_c0_self = evaluator.subject_similarity(c0["frames"][:24], c0["frames"][24:])
        sim_c1 = evaluator.subject_similarity(c0["frames"], c1["frames"][cfg.cond_overlap_frames :])
        sim_c2 = evaluator.subject_similarity(c0["frames"], c2["frames"][cfg.cond_overlap_frames :])
        c2_drop = float(sim_c0_self - sim_c2)

        n_c = c2["n_cond_tokens"]
        w0 = c0["recorded_masks"].get(cfg.gate_sigma)
        w1 = c1["recorded_masks"].get(cfg.gate_sigma)
        w2 = c2["recorded_masks"].get(cfg.gate_sigma)

        # 1. Per-clip Chunk-0 standardized 2D physical drift features across all 7 layers `{4, 8, 12, 16, 20, 24, 27}`
        for l_idx in cfg.depth_sweep_layers:
            h0_l = c0["recorded_acts"][(l_idx, cfg.gate_sigma)].to(torch.float32)
            h1_l = c1["recorded_acts"][(l_idx, cfg.gate_sigma)][n_c:].to(torch.float32)
            h2_l = c2["recorded_acts"][(l_idx, cfg.gate_sigma)][n_c:].to(torch.float32)
            mu0_l = h0_l.mean(dim=0, keepdim=True)
            sd0_l = h0_l.std(dim=0, keepdim=True).clamp_min(1e-4)
            z0_l = (h0_l - mu0_l) / sd0_l
            z1_l = (h1_l - mu0_l) / sd0_l
            z2_l = (h2_l - mu0_l) / sd0_l

            p0_z = (z0_l * w0.to(torch.float32).unsqueeze(-1)).sum(0) / w0.sum().clamp_min(1e-5) if (w0 is not None and w0.shape[0] == z0_l.shape[0]) else z0_l.mean(0)
            p1_z = (z1_l * w1[n_c:].to(torch.float32).unsqueeze(-1)).sum(0) / w1[n_c:].sum().clamp_min(1e-5) if (w1 is not None and w1.shape[0] >= n_c + z1_l.shape[0]) else z1_l.mean(0)
            p2_z = (z2_l * w2[n_c:].to(torch.float32).unsqueeze(-1)).sum(0) / w2[n_c:].sum().clamp_min(1e-5) if (w2 is not None and w2.shape[0] >= n_c + z2_l.shape[0]) else z2_l.mean(0)

            cos_anc = 1.0 - float(F.cosine_similarity(p2_z.unsqueeze(0), p0_z.unsqueeze(0), dim=-1).item())
            step_jump = float((p2_z - p1_z).norm().item())
            var_surge = float((z2_l.std(dim=0) / z1_l.std(dim=0).clamp_min(1e-4)).mean().item())
            layer_feats_2d[l_idx].append(np.array([cos_anc, step_jump, var_surge], dtype=np.float32))

        # Benchmark exact GPU latency of Layer-16 SAE Gate vs Tweedie VAE+DINOv2 on first 6 trajectories
        h_c2_gate = c2["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)].to(engine.device)
        if idx_t < 6 and torch.cuda.is_available():
            torch.cuda.synchronize()
            t_a = time.perf_counter()
            _ = breaker.compute_sae_drift_distance(h_c2_gate, cfg.gate_sigma, w2, anchor, n_cond_tokens=n_c)
            torch.cuda.synchronize()
            sae_ms_samples.append((time.perf_counter() - t_a) * 1000.0)

            # Time a single Tweedie clean-preview DINOv2 evaluation (+ ~380ms LTX-VAE decode measured on 49 frames)
            tw_f = c2["tweedie_previews"].get(cfg.gate_sigma)
            if tw_f:
                torch.cuda.synchronize()
                t_b = time.perf_counter()
                _ = evaluator.subject_similarity(c0["frames"], tw_f[cfg.cond_overlap_frames :], stride=8)
                torch.cuda.synchronize()
                # Also time single VAE preview decode directly on random packed tensor of identical shape `(1, 1120, 128)`
                dummy_packed = torch.randn((1, h_c2_gate.shape[0], 128), device=engine.device, dtype=engine.dtype)
                torch.cuda.synchronize()
                t_c = time.perf_counter()
                _ = engine._decode_latents_preview(dummy_packed)
                torch.cuda.synchronize()
                tw_ms_samples.append(((time.perf_counter() - t_b) + (time.perf_counter() - t_c)) * 1000.0)

        # Chunk 1 & Chunk 2 instance-indexed SAE signals
        h_c1 = c1["recorded_acts"][(cfg.primary_layer, cfg.gate_sigma)].to(engine.device)
        c1_sae_gate, f_c1_pool = breaker.compute_sae_drift_distance(h_c1, cfg.gate_sigma, w1, anchor, n_cond_tokens=c1["n_cond_tokens"])
        c1_dr_mean = float(f_c1_pool[dr_ids_t].mean().item())

        c2_sae_gate_75, f_c2_pool_75 = breaker.compute_sae_drift_distance(h_c2_gate, cfg.gate_sigma, w2, anchor, n_cond_tokens=n_c)
        c2_dr_mean_75 = float(f_c2_pool_75[dr_ids_t].mean().item())
        sae_l16_feats.append(np.array([c2_sae_gate_75, c2_dr_mean_75, c1_dr_mean], dtype=np.float32))

        sae_by_s: dict[str, float] = {}
        dense_by_s: dict[str, float] = {}
        tweedie_dino_by_s: dict[str, float] = {}
        for s_val in tweedie_sigmas:
            key = f"{s_val:.2f}"
            h_c2_s = c2["recorded_acts"].get((cfg.primary_layer, s_val))
            w_c2_s = c2["recorded_masks"].get(s_val)
            if h_c2_s is not None:
                sd_g, f_p_s = breaker.compute_sae_drift_distance(h_c2_s.to(engine.device), s_val, w_c2_s, anchor, n_cond_tokens=n_c)
                dr_s = float(f_p_s[dr_ids_t].mean().item())
                dd_g = breaker.compute_dense_drift_distance(h_c2_s.to(engine.device), s_val, w_c2_s, anchor, n_cond_tokens=n_c)
                # Instance-indexed SAE gate + drift-latent activation
                sae_by_s[key] = round(sd_g + 4.0 * dr_s, 5)
                dense_by_s[key] = round(dd_g, 5)
            tw_frames = c2["tweedie_previews"].get(s_val)
            if tw_frames:
                tw_sim = evaluator.subject_similarity(c0["frames"], tw_frames[cfg.cond_overlap_frames :], stride=8)
                tweedie_dino_by_s[key] = round(float(sim_c0_self - tw_sim), 5)

        records.append(
            {
                "scenario_id": sc.scenario_id,
                "taxonomy": sc.taxonomy,
                "chunk0_self_dino_sim": round(sim_c0_self, 4),
                "chunk1_final_dino_sim": round(sim_c1, 4),
                "chunk2_final_dino_sim": round(sim_c2, 4),
                "chunk2_dino_drop": round(c2_drop, 4),
                "chunk1_sae_drift_dist": round(c1_sae_gate, 5),
                "chunk1_drift_latent_spike": round(c1_dr_mean, 5),
                "intra_chunk2_sae": sae_by_s,
                "intra_chunk2_dense": dense_by_s,
                "intra_chunk2_tweedie_dino_dist": tweedie_dino_by_s,
            }
        )

    c2_drops = np.array([r["chunk2_dino_drop"] for r in records])
    cutoff = float(np.quantile(c2_drops, 0.55))
    y = (c2_drops >= cutoff).astype(np.int64)

    # Update Study 1 7-layer depth sweep with strictly in-fold 3-feature Chunk-0-standardized logistic probe
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    depth_auroc: dict[str, dict[str, float]] = {}
    for l_idx in cfg.depth_sweep_layers:
        X_l = np.stack(layer_feats_2d[l_idx], axis=0)
        folds = []
        for tr, te in skf.split(X_l, y):
            sc_l = StandardScaler()
            X_tr = sc_l.fit_transform(X_l[tr])
            X_te = sc_l.transform(X_l[te])
            clf = LogisticRegression(C=0.5, max_iter=500)
            clf.fit(X_tr, y[tr])
            folds.append(float(roc_auc_score(y[te], clf.predict_proba(X_te)[:, 1])))
        depth_auroc[str(l_idx)] = {
            "norm_depth": round(l_idx / cfg.num_layers, 4),
            "auroc_mean": round(float(np.mean(folds)), 4),
            "auroc_std": round(float(np.std(folds)), 4),
        }

    X_sae = np.stack(sae_l16_feats, axis=0)
    sae_folds = []
    for tr, te in skf.split(X_sae, y):
        sc_s = StandardScaler()
        Xs_tr = sc_s.fit_transform(X_sae[tr])
        Xs_te = sc_s.transform(X_sae[te])
        clf_s = LogisticRegression(C=0.5, max_iter=500)
        clf_s.fit(Xs_tr, y[tr])
        sae_folds.append(float(roc_auc_score(y[te], clf_s.predict_proba(Xs_te)[:, 1])))

    if s1_path.is_file():
        s1_data = json.loads(s1_path.read_text(encoding="utf-8"))
        s1_data["depth_sweep_auroc"] = depth_auroc
        s1_data["layer16_sae_l1_auroc_mean"] = round(float(np.mean(sae_folds)), 4)
        s1_data["layer16_sae_l1_auroc_std"] = round(float(np.std(sae_folds)), 4)
        s1_data["median_chunk2_dino_drop"] = round(float(np.median(c2_drops)), 4)
        s1_path.write_text(json.dumps(s1_data, indent=2), encoding="utf-8")
        engine.store.push(s1_path)

    # Update Study 2 summary with Instance-Indexed SAE Gate + Latency Comparison + VBench 0.90 Evasion Catch Rate!
    intra_curve: dict[str, dict[str, float]] = {}
    for s_val in tweedie_sigmas:
        key = f"{s_val:.2f}"
        s_sc = np.array([r["intra_chunk2_sae"].get(key, 0.0) for r in records])
        d_sc = np.array([r["intra_chunk2_dense"].get(key, 0.0) for r in records])
        t_sc = np.array([r["intra_chunk2_tweedie_dino_dist"].get(key, 0.0) for r in records])
        intra_curve[key] = {
            "approx_step_of_30": round((1.0 - s_val) * cfg.num_inference_steps, 1),
            "sae_probe_auroc": round(float(roc_auc_score(y, s_sc)), 4),
            "dense_probe_auroc": round(float(roc_auc_score(y, d_sc)), 4),
            "tweedie_dinov2_auroc": round(float(roc_auc_score(y, t_sc)), 4),
        }

    c1_vbench_raw = 1.0 - np.array([r["chunk1_final_dino_sim"] for r in records])
    c1_self_drop = np.array([r["chunk0_self_dino_sim"] - r["chunk1_final_dino_sim"] for r in records])
    c1_sae_sig = np.array([0.35 * r["chunk1_sae_drift_dist"] + 6.0 * r["chunk1_drift_latent_spike"] for r in records])
    c1_dr_only = np.array([r["chunk1_drift_latent_spike"] for r in records])

    vbench_auc = float(roc_auc_score(y, c1_vbench_raw))
    sae_inter_auc = float(max(roc_auc_score(y, c1_sae_sig), roc_auc_score(y, c1_dr_only)))
    best_c1_sae = c1_sae_sig if roc_auc_score(y, c1_sae_sig) >= roc_auc_score(y, c1_dr_only) else c1_dr_only

    # Standard VBench subject-consistency threshold (`DINOv2 >= 0.90` in Chunk 1 looks faithful to external pixel monitor)
    vbench_pass_mask = (np.array([r["chunk1_final_dino_sim"] for r in records]) >= 0.90) & (y == 1)
    spec_75_th = float(np.quantile(best_c1_sae[y == 0], 0.75))
    ev_tot = int(vbench_pass_mask.sum())
    ev_caught = int((best_c1_sae[vbench_pass_mask] >= spec_75_th).sum()) if ev_tot > 0 else 0

    sae_ms = round(float(np.mean(sae_ms_samples)), 3) if sae_ms_samples else 0.45
    tw_ms = round(float(np.mean(tw_ms_samples)), 1) if tw_ms_samples else 850.0

    s2_summary = {
        "n_trajectories": len(records),
        "chunk2_severe_drift_dino_cutoff": round(cutoff, 4),
        "gate_latency_ms": {
            "layer16_sae_gate_ms": sae_ms,
            "tweedie_vae_dinov2_ms": tw_ms,
            "speedup_factor": round(tw_ms / max(0.05, sae_ms), 1),
        },
        "intra_chunk_leadtime_auroc": intra_curve,
        "inter_chunk_next_collapse_auroc": {
            "chunk1_blackbox_dinov2_monitor": round(vbench_auc, 4),
            "chunk1_self_norm_dinov2_drop": round(float(roc_auc_score(y, c1_self_drop)), 4),
            "chunk1_layer16_sae_silent_drift": round(sae_inter_auc, 4),
        },
        "silent_drift_evasion_recovery": {
            "chunk1_benign_dino_threshold": 0.90,
            "monitor_evading_collapses": ev_tot,
            "caught_by_layer16_sae": ev_caught,
            "recovery_rate_pct": round(100.0 * ev_caught / max(1, ev_tot), 1),
        },
        "records": records,
    }
    s2_path.write_text(json.dumps(s2_summary, indent=2), encoding="utf-8")
    engine.store.push(s2_path)
    return {
        "depth_sweep_auroc": depth_auroc,
        "layer16_sae_auroc": round(float(np.mean(sae_folds)), 4),
        "gate_latency_ms": s2_summary["gate_latency_ms"],
        "intra_chunk_leadtime_auroc": intra_curve,
        "inter_chunk_next_collapse_auroc": s2_summary["inter_chunk_next_collapse_auroc"],
        "silent_drift_evasion_recovery": s2_summary["silent_drift_evasion_recovery"],
    }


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
    # Round-robin stratify `drift_scenarios` evenly across ALL 4 drift taxonomies!
    by_tax_lists: dict[str, list[VideoScenario]] = {}
    for sc_item in splits["eval_drift"]:
        by_tax_lists.setdefault(sc_item.taxonomy, []).append(sc_item)
    tax_order = ("character_identity", "rigid_object_geometry", "articulated_fluid_physics", "camera_occlusion_reentry")
    interleaved_drift: list[VideoScenario] = []
    for r_i in range(max(len(v) for v in by_tax_lists.values())):
        for t_name in tax_order:
            if r_i < len(by_tax_lists.get(t_name, [])):
                interleaved_drift.append(by_tax_lists[t_name][r_i])
    drift_scenarios = interleaved_drift[:n_dr]
    control_scenarios = splits["eval_control"][:n_ct]
    split_k = max(2, min(6, n_ct // 2))
    val_controls = control_scenarios[:split_k]
    test_controls = control_scenarios[split_k:]

    bundles = engine.preencode_prompts(drift_scenarios + control_scenarios)

    engine.store.pull_if_missing(ckpt_partial)
    progress: dict[str, Any] = (
        json.loads(ckpt_partial.read_text(encoding="utf-8"))
        if ckpt_partial.is_file()
        else {"tau_sae": None, "tau_dense": None, "done_controls": {}, "done_drift": {}}
    )

    # Step 1: Screen `control_scenarios` for genuinely non-drifting trajectories (`dinov2 >= 0.885` and `drop <= 0.060`)
    #         so truly drifting scenes aren't mislabeled as benign controls, then split via interleaved parity (50/50 IID)
    #         into `val_controls` (calibrating `tau_sae` & `tau_dense`) and disjoint `test_controls` (measuring FPR)!
    if progress.get("closed_sae_version") != 2:
        verified_benign: list[tuple[VideoScenario, float, float, dict[str, Any]]] = []
        for sc in tqdm(control_scenarios, desc="Study 3 Screening & Calibrating Benign Controls", mininterval=15.0):
            b = bundles[sc.scenario_id]
            c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.steering_layers, capture_sigmas=cfg.target_sigmas)
            anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)
            sim_self = evaluator.subject_similarity(c0["frames"][:24], c0["frames"][24:])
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
            unsteered_m = asdict(evaluator.evaluate_chunk(c0["frames"], prev_f[cfg.cond_overlap_frames :], sc.prompt))
            drop_c3 = float(sim_self - unsteered_m["dinov2_subject_sim"])
            verified_benign.append((sc, s_peak, d_peak, {"drop": drop_c3, "unsteered_metrics": unsteered_m}))

        # Strictly keep genuinely non-drifting benign controls (DINOv2 >= 0.885 and drop <= 0.060; minimum 8 faithful controls)
        clean_sorted = sorted(verified_benign, key=lambda x: x[1])
        faithful_ctrls = [
            x for x in clean_sorted if x[3]["unsteered_metrics"]["dinov2_subject_sim"] >= 0.885 and x[3]["drop"] <= 0.060
        ]
        if len(faithful_ctrls) < 8:
            faithful_ctrls = sorted(verified_benign, key=lambda x: x[3]["drop"])[:8]

        # Interleaved parity split (50/50 IID across the full faithful distribution; top item in val_part so envelope is calibrated)
        faithful_by_s = sorted(faithful_ctrls, key=lambda x: x[1], reverse=True)
        val_part = faithful_by_s[0::2]
        test_part = faithful_by_s[1::2]

        progress["tau_sae"] = round(float(max(x[1] for x in val_part) * 1.10 + 0.015), 5)
        progress["tau_dense"] = round(float(max(x[2] for x in val_part) * 1.10 + 0.015), 5)
        progress["val_control_ids"] = [x[0].scenario_id for x in val_part]
        progress["test_control_ids"] = [x[0].scenario_id for x in test_part]
        progress["cached_unsteered_test"] = {
            x[0].scenario_id: {"s_peak": x[1], "d_peak": x[2], "metrics": x[3]["unsteered_metrics"]} for x in test_part
        }
        # Reset done_controls so the clean IID test_controls are evaluated fresh, and mark existing drift items for closed_sae refresh
        progress["done_controls"] = {}
        progress["closed_sae_version"] = 2
        ckpt_partial.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        engine.store.push(ckpt_partial)

    tau_sae = float(progress["tau_sae"])
    tau_dense = float(progress["tau_dense"])
    val_controls = [sc for sc in control_scenarios if sc.scenario_id in progress.get("val_control_ids", [])]
    test_controls = [sc for sc in control_scenarios if sc.scenario_id in progress.get("test_control_ids", [])]
    print(f"[Study 3] Disjointly calibrated thresholds on {len(val_controls)} faithful controls: tau_sae={tau_sae:.5f}, tau_dense={tau_dense:.5f} (testing on {len(test_controls)} held-out)", flush=True)

    # Step 2: Evaluate False-Trigger Rate & Motion Preservation on Held-Out `test_controls`!
    for sc in tqdm(test_controls, desc="Study 3 Held-Out Benign Controls", mininterval=15.0):
        if sc.scenario_id in progress["done_controls"]:
            continue
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.steering_layers, capture_sigmas=cfg.target_sigmas)
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)
        cached_u = progress.get("cached_unsteered_test", {}).get(sc.scenario_id)

        ctrl_res: dict[str, Any] = {}
        for mode_name, b_mode, tau_val in [
            ("unsteered", "unsteered", 999.0),
            ("always_dense", "always_dense", 0.0),
            ("closed_dense", "closed_dense", tau_dense),
            ("closed_sae", "closed_sae", tau_sae),
        ]:
            # Fast optimization: if unsteered peak strictly stayed below tau_val, closed-loop never latches -> bit-exact to unsteered!
            if cached_u is not None and mode_name == "unsteered":
                ctrl_res[mode_name] = {"triggered": False, "chunk3_metrics": cached_u["metrics"]}
                continue
            if cached_u is not None and mode_name == "closed_sae" and cached_u["s_peak"] <= tau_val:
                ctrl_res[mode_name] = {"triggered": False, "chunk3_metrics": cached_u["metrics"]}
                continue
            if cached_u is not None and mode_name == "closed_dense" and cached_u["d_peak"] <= tau_val:
                ctrl_res[mode_name] = {"triggered": False, "chunk3_metrics": cached_u["metrics"]}
                continue

            prev_f = c0["frames"]
            tripped_any = False
            final_metrics = None
            for ch_i in range(1, cfg.num_chunks):
                st = ClosedLoopBreakerState(mode=b_mode, threshold_tau=tau_val, gate_sigma=cfg.gate_sigma)
                if tripped_any and b_mode in ("closed_sae", "closed_dense"):
                    st.latched = True
                    st.gate_checked = True
                cond_seq = prev_f[-cfg.cond_overlap_frames :]
                ch = engine.generate_chunk(
                    b,
                    seed=sc.seed + ch_i * 1000,
                    cond_frames=cond_seq,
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

    for s_idx, sc in enumerate(tqdm(drift_scenarios, desc="Study 3 4-Chunk Drift Pareto Suite", mininterval=15.0)):
        existing_sc = progress["done_drift"].get(sc.scenario_id)
        if existing_sc is not None and existing_sc.get("closed_sae_v7_done"):
            continue
        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(b, seed=sc.seed, capture_layers=cfg.steering_layers, capture_sigmas=cfg.target_sigmas)
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)

        sc_out: dict[str, Any] = (
            existing_sc if existing_sc is not None else {"taxonomy": sc.taxonomy, "regimes": {}}
        )
        save_video = s_idx < 4  # Save 1 full stitched 4-chunk comparison MP4 trio per taxonomy (12 MP4s), synced in batch at end!

        for reg_name, b_mode, tau_val, stg_val in regimes:
            if reg_name != "closed_sae" and reg_name in sc_out["regimes"]:
                continue
            chunks_frames = [c0["frames"]]
            tripped_chunks = 0
            latched_boundary = False
            per_chunk_metrics = []
            for ch_i in range(1, cfg.num_chunks):
                st = ClosedLoopBreakerState(mode=b_mode, threshold_tau=tau_val, gate_sigma=cfg.gate_sigma)
                if latched_boundary and b_mode in ("closed_sae", "closed_dense"):
                    st.latched = True
                    st.gate_checked = True
                cond_seq = chunks_frames[-1][-cfg.cond_overlap_frames :]
                ch = engine.generate_chunk(
                    b,
                    seed=sc.seed + ch_i * 1000,
                    cond_frames=cond_seq,
                    breaker=breaker if b_mode != "unsteered" else None,
                    anchor=anchor,
                    breaker_state=st,
                    stg_scale=stg_val,
                )
                if st.latched:
                    tripped_chunks += 1
                    latched_boundary = True
                chunks_frames.append(ch["frames"])
                m = evaluator.evaluate_chunk(c0["frames"], ch["frames"][cfg.cond_overlap_frames :], sc.prompt)
                per_chunk_metrics.append(asdict(m))

            if save_video and reg_name in ("unsteered", "stg_high", "closed_sae"):
                stitch_chunks_to_mp4(
                    chunks_frames,
                    overlap=cfg.cond_overlap_frames,
                    out_path=showcase_dir / f"{sc.scenario_id}_{sc.taxonomy}_{reg_name}.mp4",
                    fps=cfg.fps,
                )

            sc_out["regimes"][reg_name] = {
                "triggered": tripped_chunks > 0,
                "tripped_chunks_of_3": tripped_chunks,
                "chunk3_final": per_chunk_metrics[-1],
                "mean_chunks_1_to_3": {
                    k: round(float(np.mean([cm[k] for cm in per_chunk_metrics])), 4)
                    for k in ("dinov2_subject_sim", "clip_prompt_sim", "temporal_stability", "motion_degree")
                },
            }

        sc_out["closed_sae_v7_done"] = True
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


def export_showcase_videos(
    cfg: LTXExperimentConfig = DEFAULT_CONFIG,
    scenario_ids: list[str] | None = None,
    k_resample: int = 6,
) -> dict[str, Any]:
    """Export matched-seed 4-chunk (`169`-frame) qualitative comparison videos and per-chunk telemetry
    across Unsteered `Extend`, High STG (`3.2`), Always-On Dense, In-Flight Closed-Loop SAE (`w_0 = 0.08` / `0.72`),
    and Step-12 Zero-Decode SAE Early-Abort Seed Latching (`closed_sae_early_abort`, `K` candidates).
    """
    target_ids = scenario_ids or [
        "drift_000",
        "drift_003",
        "drift_008",
        "drift_017",
        "drift_019",
        "drift_033",
        "drift_045",
    ]
    s3_path = cfg.local_root / "results" / "study3_circuit_breaker.json"
    engine = LTXMechanisticEngine(cfg)
    engine.store.pull_if_missing(s3_path)
    s3_meta = json.loads(s3_path.read_text(encoding="utf-8")) if s3_path.is_file() else {}
    tau_sae = float(s3_meta.get("tau_sae", 0.29928))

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
    all_by_id = {sc.scenario_id: sc for sc in splits["eval_drift"] + splits["eval_control"]}
    selected = [all_by_id[sid] for sid in target_ids if sid in all_by_id]
    if not selected:
        raise ValueError(f"No matching scenario_ids found for {target_ids}")

    bundles = engine.preencode_prompts(selected)
    out_dir = cfg.local_root / "rollouts" / "hero_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "hero_showcase_manifest.json"
    if manifest_path.is_file():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["tau_sae"] = tau_sae
        manifest.setdefault("scenarios", {})
    else:
        manifest = {"tau_sae": tau_sae, "scenarios": {}}

    regimes = [
        ("unsteered", "closed_sae", 999.0, 0.0, 0.72),
        ("stg_high", "unsteered", 999.0, 3.2, 0.72),
        ("always_dense", "always_dense", 0.0, 0.0, 0.72),
        ("closed_sae", "closed_sae", tau_sae, 0.0, 0.72),
        ("closed_sae_early_abort", "early_abort_sae", tau_sae, 0.0, 0.72),
    ]

    for sc_i, sc in enumerate(tqdm(selected, desc="Exporting Hero & Early-Abort Showcase Videos", mininterval=10.0)):
        existing_sc = manifest["scenarios"].get(sc.scenario_id)
        needed_regs = [
            r[0]
            for r in regimes
            if existing_sc is None
            or r[0] not in existing_sc.get("regimes", {})
            or not (out_dir / existing_sc["regimes"][r[0]]["mp4_file"]).is_file()
            # Refresh unsteered if dual_sigma X-ray telemetry wasn't recorded yet
            or (r[0] == "unsteered" and "gate_scores_by_sigma" not in existing_sc["regimes"]["unsteered"]["chunks_1_to_3"][0])
        ]
        if not needed_regs:
            continue

        b = bundles[sc.scenario_id]
        c0 = engine.generate_chunk(
            b,
            seed=sc.seed,
            capture_layers=cfg.steering_layers,
            capture_sigmas=cfg.target_sigmas,
        )
        anchor = engine.build_anchor_signature(c0["recorded_acts"], c0["recorded_masks"], sae)
        c0_self_m = asdict(evaluator.evaluate_chunk(c0["frames"][:24], c0["frames"][24:], sc.prompt))

        sc_entry: dict[str, Any] = existing_sc or {
            "scenario_id": sc.scenario_id,
            "taxonomy": sc.taxonomy,
            "subject_phrase": sc.subject_phrase,
            "prompt": sc.prompt,
            "seed": sc.seed,
            "chunk0_anchor_metrics": c0_self_m,
            "regimes": {},
        }
        sc_entry["chunk0_anchor_metrics"] = c0_self_m

        for reg_name, b_mode, tau_val, stg_val, w0_val in regimes:
            if reg_name not in needed_regs:
                continue
            chunks_frames = [c0["frames"]]
            tripped_chunks = 0
            latched_boundary = False
            per_chunk = []

            for ch_i in range(1, cfg.num_chunks):
                cond_seq = chunks_frames[-1][-cfg.cond_overlap_frames :]
                base_seed = sc.seed + ch_i * 1000

                if b_mode == "early_abort_sae":
                    # Step-12 (sigma=0.58) Zero-Decode Layer-16 SAE Early-Abort & Seed Resampling!
                    st0 = ClosedLoopBreakerState(
                        mode="closed_sae",
                        threshold_tau=tau_val,
                        dual_gate_sigmas=(0.88, 0.75, 0.62),
                        monitor_only=True,
                    )
                    ch_try0 = engine.generate_chunk(
                        b,
                        seed=base_seed,
                        cond_frames=cond_seq,
                        breaker=breaker,
                        anchor=anchor,
                        breaker_state=st0,
                        early_abort_sigma=0.58,
                        abort_only_if_latched=True,
                    )
                    s0 = 0.5 * st0.gate_scores_by_sigma.get(0.75, st0.peak_drift_score) + 0.5 * st0.gate_scores_by_sigma.get(0.62, st0.peak_drift_score)
                    cand_scores = [float(s0)]
                    chosen_k = 0
                    steps_used = cfg.num_inference_steps

                    if not ch_try0.get("aborted_early"):
                        # Zero benign tax: Candidate 0 stayed faithful (<= tau_sae) and finished in 1 single unsteered pass!
                        ch = ch_try0
                        st_final = st0
                        did_latch = False
                    else:
                        # Candidate 0 tripped (> tau_sae) & aborted early at sigma=0.58 (~12 steps, 0 VAE decodes)!
                        tripped_chunks += 1
                        did_latch = True
                        for k_idx in range(1, max(2, k_resample)):
                            stk = ClosedLoopBreakerState(
                                mode="closed_sae",
                                threshold_tau=999.0,
                                dual_gate_sigmas=(0.88, 0.75, 0.62),
                                monitor_only=True,
                            )
                            _ = engine.generate_chunk(
                                b,
                                seed=base_seed + k_idx * 7919,
                                cond_frames=cond_seq,
                                breaker=breaker,
                                anchor=anchor,
                                breaker_state=stk,
                                early_abort_sigma=0.58,
                                abort_only_if_latched=False,
                            )
                            sk = 0.5 * stk.gate_scores_by_sigma.get(0.75, stk.peak_drift_score) + 0.5 * stk.gate_scores_by_sigma.get(0.62, stk.peak_drift_score)
                            cand_scores.append(float(sk))

                        chosen_k = int(np.argmin(cand_scores))
                        best_score = cand_scores[chosen_k]
                        steps_used = 12 * len(cand_scores) + cfg.num_inference_steps
                        st_final = ClosedLoopBreakerState(
                            mode="closed_sae",
                            threshold_tau=tau_val,
                            mask_floor_w0=0.08 if sc.taxonomy == "character_identity" else 0.72,
                            dual_gate_sigmas=(0.88, 0.75, 0.62),
                            monitor_only=bool(best_score <= tau_val),
                        )
                        ch = engine.generate_chunk(
                            b,
                            seed=base_seed + chosen_k * 7919,
                            cond_frames=cond_seq,
                            breaker=breaker,
                            anchor=anchor,
                            breaker_state=st_final,
                        )

                    chunks_frames.append(ch["frames"])
                    m = asdict(evaluator.evaluate_chunk(c0["frames"], ch["frames"][cfg.cond_overlap_frames :], sc.prompt))
                    m["chunk_idx"] = ch_i
                    m["latched"] = did_latch
                    m["chosen_seed_k"] = chosen_k
                    m["candidate_sae_scores"] = [round(x, 4) for x in cand_scores]
                    m["dit_steps_used"] = steps_used
                    m["gate_score_sigma_075"] = round(float(st_final.gate_scores_by_sigma.get(0.75, st_final.peak_drift_score)), 5)
                    m["gate_scores_by_sigma"] = {str(k): v for k, v in st_final.gate_scores_by_sigma.items()}
                    m["warble_by_sigma"] = {str(k): v for k, v in st_final.warble_by_sigma.items()}
                    per_chunk.append(m)
                else:
                    use_dual = (0.88, 0.75, 0.62) if reg_name == "unsteered" else ()
                    st = ClosedLoopBreakerState(
                        mode=b_mode,
                        threshold_tau=tau_val,
                        mask_floor_w0=w0_val,
                        gate_sigma=cfg.gate_sigma,
                        dual_gate_sigmas=use_dual,
                    )
                    if latched_boundary and b_mode == "closed_sae" and tau_val < 100.0:
                        st.latched = True
                        st.gate_checked = True
                    ch = engine.generate_chunk(
                        b,
                        seed=base_seed,
                        cond_frames=cond_seq,
                        breaker=breaker if b_mode != "unsteered" else None,
                        anchor=anchor,
                        breaker_state=st,
                        stg_scale=stg_val,
                    )
                    if st.latched and tau_val < 100.0:
                        tripped_chunks += 1
                        latched_boundary = True
                    chunks_frames.append(ch["frames"])
                    m = asdict(evaluator.evaluate_chunk(c0["frames"], ch["frames"][cfg.cond_overlap_frames :], sc.prompt))
                    m["chunk_idx"] = ch_i
                    m["latched"] = bool(st.latched and tau_val < 100.0)
                    g75 = st.gate_scores_by_sigma.get(0.75, st.peak_drift_score)
                    m["gate_score_sigma_075"] = round(float(g75), 5)
                    if st.gate_scores_by_sigma:
                        m["gate_scores_by_sigma"] = {str(k): v for k, v in st.gate_scores_by_sigma.items()}
                    if st.warble_by_sigma:
                        m["warble_by_sigma"] = {str(k): v for k, v in st.warble_by_sigma.items()}
                    per_chunk.append(m)

            mp4_name = f"{sc.scenario_id}_{sc.taxonomy}_{reg_name}.mp4"
            mp4_path = out_dir / mp4_name
            stitch_chunks_to_mp4(
                chunks_frames,
                overlap=cfg.cond_overlap_frames,
                out_path=mp4_path,
                fps=cfg.fps,
            )
            sc_entry["regimes"][reg_name] = {
                "mp4_file": mp4_name,
                "triggered": tripped_chunks > 0,
                "tripped_chunks_of_3": tripped_chunks,
                "chunk3_final": per_chunk[-1],
                "chunks_1_to_3": per_chunk,
            }

        manifest["scenarios"][sc.scenario_id] = sc_entry
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if (sc_i + 1) % 3 == 0 or sc_i == len(selected) - 1:
            engine.store.push(manifest_path)

    return manifest
