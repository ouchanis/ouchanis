"""
Run a small DRL reward sweep (thesis ablation) and write one report per config.

Run from repository root so `federated` imports resolve:

    python federated/scripts/run_drl_sweep.py
    python federated/scripts/run_drl_sweep.py --timesteps 5000 --algos DQN

Outputs: JSON reports under `federated/reports/` with unique suffixes.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Ensure repo root is importable even if executed from elsewhere.
# File: <repo>/federated/scripts/run_drl_sweep.py -> parents[2] == <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from federated.drl_gateway.env import GatewayRewardConfig
from federated.orchestration.drl_only_run import run_drl_gateway_only


def _parse_algos(s: str) -> list[str]:
    items = [x.strip() for x in (s or "").split(",") if x.strip()]
    return [x.upper() for x in items] if items else []


def main() -> None:
    p = argparse.ArgumentParser(description="DRL-only reward sweep (writes one report per config)")
    p.add_argument("--mode", type=str, default="realistic")
    p.add_argument("--n-fogs", type=int, default=2)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--max-steps-episode", type=int, default=2000)
    p.add_argument("--timesteps", type=int, default=25_000)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--algos",
        type=str,
        default="DQN,PPO,A2C",
        help="Comma-separated algos (default: DQN,PPO,A2C)",
    )
    p.add_argument(
        "--metrics-eval-episodes",
        type=int,
        default=20,
        help="If >0, compute TP/TN/FP/FN-derived metrics from saved best_model.zip",
    )
    p.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional tag appended to report suffixes",
    )
    args = p.parse_args()

    algos = _parse_algos(args.algos)
    if not algos:
        algos = ["DQN", "PPO", "A2C"]

    # Small grid aligned with the literature: (FN, FP) tradeoff + Observe cost.
    grid: list[GatewayRewardConfig] = [
        # symmetric baseline
        GatewayRewardConfig(false_positive_penalty=2.0, false_negative_penalty=2.0, observe_cost=0.1),
        # recall-oriented (FN heavier)
        GatewayRewardConfig(false_positive_penalty=1.0, false_negative_penalty=4.0, observe_cost=0.1),
        # FP-oriented (FP heavier)
        GatewayRewardConfig(false_positive_penalty=4.0, false_negative_penalty=1.0, observe_cost=0.1),
        # observe ablations (encourage faster decisions)
        GatewayRewardConfig(false_positive_penalty=1.0, false_negative_penalty=4.0, observe_cost=0.2),
        GatewayRewardConfig(false_positive_penalty=1.0, false_negative_penalty=4.0, observe_cost=0.05),
    ]

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""

    for i, cfg in enumerate(grid):
        suffix = (
            f"sweep_{run_id}{tag}_i{i}"
            f"_fp{cfg.false_positive_penalty:g}"
            f"_fn{cfg.false_negative_penalty:g}"
            f"_obs{cfg.observe_cost:g}"
        )
        out = run_drl_gateway_only(
            n_fogs=int(args.n_fogs),
            max_clients=int(args.max_clients),
            min_flows=int(args.min_flows),
            mode=str(args.mode),
            drl_total_timesteps_per_fog=int(args.timesteps),
            drl_window_size=int(args.window),
            drl_max_steps_episode=int(args.max_steps_episode),
            drl_eval_freq=int(args.eval_freq),
            drl_seed=int(args.seed),
            drl_algos=list(algos),
            drl_reward_config=cfg,
            drl_metrics_eval_episodes=int(args.metrics_eval_episodes),
            drl_report_suffix=suffix,
        )

        # Print a small progress line; full results are in the JSON report.
        print(
            json.dumps(
                {
                    "suffix": suffix,
                    "reward_config": asdict(cfg),
                    "n_fogs": args.n_fogs,
                    "timesteps": args.timesteps,
                    "algos": algos,
                    "done": True,
                }
            )
        )


if __name__ == "__main__":
    main()

