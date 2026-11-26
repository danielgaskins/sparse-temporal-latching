"""CLI entrypoint (`stl`) for Sparse Temporal Latching."""

from __future__ import annotations

import argparse
import json
import sys

from .config import DEFAULT_CONFIG
from .pipeline import (
    export_showcase_videos,
    refresh_probes_study1_and_study2,
    run_study1_sae_and_depth,
    run_study2_silent_drift,
    run_study3_circuit_breaker,
)
from .plotting import render_all_figures
from .prompts import save_benchmark_jsonl


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stl", description="Sparse Temporal Latching on LTX-Video 2B.")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-benchmark", help="Write deterministic JSONL benchmark files.")
    g.add_argument("--n-train", type=int, default=DEFAULT_CONFIG.n_sae_train_clips)

    s1 = sub.add_parser("run-study1", help="Run Study 1: Spacetime activation caching, 16k JumpReLU SAE training, and 7-layer depth sweep.")
    s1.add_argument("--n-train-clips", type=int, default=DEFAULT_CONFIG.n_sae_train_clips)
    s1.add_argument("--n-depth-pairs", type=int, default=40)
    s1.add_argument("--recalibrate", action="store_true", help="Warm-polish existing 16k SAE checkpoint & recompute token-level attribution + matched-conditioning depth sweep.")

    s2 = sub.add_parser("run-study2", help="Run Study 2: Tweedie clean-preview intra-chunk lead time & inter-chunk Silent Drift.")
    s2.add_argument("--n-trajectories", type=int, default=40)

    s3 = sub.add_parser("run-study3", help="Run Study 3: Closed-Loop Subject-Routed SAE Circuit Breaker vs. STG & Dense baselines.")
    s3.add_argument("--n-eval-drift", type=int, default=DEFAULT_CONFIG.n_eval_drift_scenarios)
    s3.add_argument("--n-eval-controls", type=int, default=DEFAULT_CONFIG.n_eval_benign_controls)

    rp = sub.add_parser("refresh-probes", help="Evaluate per-clip standardized 7-layer depth sweep & instance-indexed SAE Study 2 probes + latency.")
    rp.add_argument("--n-trajectories", type=int, default=32)

    es = sub.add_parser("export-showcase", help="Export 4-chunk matched-seed qualitative showcase MP4s & per-chunk telemetry.")
    es.add_argument(
        "--scenarios",
        nargs="+",
        default=["drift_000", "drift_003", "drift_008", "drift_017", "drift_019", "drift_033", "drift_045"],
    )
    es.add_argument("--k-resample", type=int, default=6, help="Number of early-aborted SAE candidate seeds when gate trips.")

    sub.add_parser("plot-all", help="Render 300-DPI publication figures from results/*.json.")

    ra = sub.add_parser("run-all", help="Execute Study 1 -> Study 2 -> Study 3 -> plot-all with Google Drive persistence.")
    ra.add_argument("--n-train-clips", type=int, default=DEFAULT_CONFIG.n_sae_train_clips)
    ra.add_argument("--n-depth-pairs", type=int, default=36)
    ra.add_argument("--n-study2", type=int, default=40)
    ra.add_argument("--n-eval-drift", type=int, default=DEFAULT_CONFIG.n_eval_drift_scenarios)
    ra.add_argument("--n-eval-controls", type=int, default=DEFAULT_CONFIG.n_eval_benign_controls)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = DEFAULT_CONFIG

    if args.cmd == "generate-benchmark":
        paths = save_benchmark_jsonl(cfg.local_root / "data", n_train=args.n_train)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0

    if args.cmd == "run-study1":
        res = run_study1_sae_and_depth(
            cfg,
            n_train_clips=args.n_train_clips,
            n_depth_probe_pairs=args.n_depth_pairs,
            recalibrate=args.recalibrate,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "sae_attribution"}, indent=2))
        return 0

    if args.cmd == "run-study2":
        res = run_study2_silent_drift(cfg, n_trajectories=args.n_trajectories)
        print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=2))
        return 0

    if args.cmd == "run-study3":
        res = run_study3_circuit_breaker(cfg, n_eval_drift=args.n_eval_drift, n_eval_controls=args.n_eval_controls)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "refresh-probes":
        res = refresh_probes_study1_and_study2(cfg, n_trajectories=args.n_trajectories)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "export-showcase":
        res = export_showcase_videos(cfg, scenario_ids=args.scenarios, k_resample=args.k_resample)
        print(json.dumps({"tau_sae": res["tau_sae"], "exported": list(res["scenarios"].keys())}, indent=2))
        return 0

    if args.cmd == "plot-all":
        figs = render_all_figures(cfg.local_root / "results", cfg.local_root / "figures")
        print("Rendered figures:", [str(p) for p in figs])
        return 0

    if args.cmd == "run-all":
        run_study1_sae_and_depth(cfg, n_train_clips=args.n_train_clips, n_depth_probe_pairs=args.n_depth_pairs)
        run_study2_silent_drift(cfg, n_trajectories=args.n_study2)
        run_study3_circuit_breaker(cfg, n_eval_drift=args.n_eval_drift, n_eval_controls=args.n_eval_controls)
        figs = render_all_figures(cfg.local_root / "results", cfg.local_root / "figures")
        print("All 3 studies + figures complete:", [str(p) for p in figs])
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
