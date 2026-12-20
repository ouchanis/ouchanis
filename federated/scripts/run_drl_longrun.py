"""
Run one long DRL training job (Phase 1 final run).

Designed to be the "final" experiment after a sweep picks a good reward config.

Run from repository root:

  python federated/scripts/run_drl_longrun.py --algo PPO --timesteps 1000000 --fp 4 --fn 1 --obs 0.1 --tag phase1_final
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# File: <repo>/federated/scripts/run_drl_longrun.py -> parents[2] == <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from federated.drl_gateway.env import GatewayRewardConfig
from federated.orchestration.drl_only_run import run_drl_gateway_only


def main() -> None:
    p = argparse.ArgumentParser(description="Run one long DRL job (no sweep)")
    p.add_argument("--mode", type=str, default="realistic")
    p.add_argument("--n-fogs", type=int, default=2)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--max-steps-episode", type=int, default=2000)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--algo", type=str, default="PPO", help="One of: DQN, PPO, A2C")
    p.add_argument("--metrics-eval-episodes", type=int, default=50)
    p.add_argument("--fp", type=float, default=4.0, help="False positive penalty magnitude")
    p.add_argument("--fn", type=float, default=1.0, help="False negative penalty magnitude")
    p.add_argument("--obs", type=float, default=0.1, help="Observe cost magnitude")
    p.add_argument("--correct", type=float, default=1.0, help="Reward for correct TP/TN")
    p.add_argument("--tag", type=str, default="phase1_final")
    args = p.parse_args()

    algo = str(args.algo).upper().strip()
    if algo not in ("DQN", "PPO", "A2C"):
        raise SystemExit(f"Unknown --algo {args.algo!r}. Expected DQN, PPO, or A2C.")

    cfg = GatewayRewardConfig(
        correct_reward=float(args.correct),
        false_positive_penalty=float(args.fp),
        false_negative_penalty=float(args.fn),
        observe_cost=float(args.obs),
    )

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    suffix = (
        f"long_{run_id}_{args.tag}"
        f"_{args.mode}"
        f"_algo{algo}"
        f"_ts{int(args.timesteps)}"
        f"_fp{cfg.false_positive_penalty:g}"
        f"_fn{cfg.false_negative_penalty:g}"
        f"_obs{cfg.observe_cost:g}"
        f"_seed{int(args.seed)}"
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
        drl_algos=[algo],
        drl_reward_config=cfg,
        drl_metrics_eval_episodes=int(args.metrics_eval_episodes),
        drl_report_suffix=suffix,
    )

    print(
        json.dumps(
            {
                "ok": True,
                "report_suffix": suffix,
                "algo": algo,
                "timesteps": int(args.timesteps),
                "reward_config": asdict(cfg),
                "note": "Report is under federated/reports/ as drl_gateway_after_hfl_<suffix>.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

