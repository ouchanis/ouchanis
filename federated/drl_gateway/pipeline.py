"""Run DRL gateway training using the same client partition and fog map."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from dataclasses import asdict

from federated.drl_gateway.env import GatewayRewardConfig
from federated.drl_gateway.prep import build_scaled_device_splits, resolve_feature_columns
from federated.drl_gateway.train import train_sb3_for_fog_clients
from federated.paths import REPO_ROOT, REPORTS_FL

if TYPE_CHECKING:
    from federated.monitoring.jsonl_events import JsonlEventLogger


def run_drl_gateway_after_fl(
    *,
    all_clients: Dict[str, Any],
    selected_client_ids: List[str],
    fog_map: Dict[int, List[str]],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    total_timesteps_per_fog: int = 50_000,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    seed: int = 42,
    eval_freq: int = 10_000,
    algos: Optional[List[str]] = None,
    report_suffix: str | None = None,
    event_log: Optional["JsonlEventLogger"] = None,
    reward_config: Optional[GatewayRewardConfig] = None,
    metrics_eval_episodes: Optional[int] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    For each fog and each algo, train an SB3 agent on a gateway that uniformly
    samples only that fog's clients.

    Uses the same per-`src_ip` tables as HFL (`all_clients`), restricted to
    `selected_client_ids`, with temporal split + global scaler fit on pooled train
    (numeric features only, zero-variance columns dropped).

    ``reward_config`` controls asymmetric FP/FN penalties and Observe cost (see
    :class:`~federated.drl_gateway.env.GatewayRewardConfig`). When
    ``metrics_eval_episodes`` is set, each training run loads the saved best SB3
    checkpoint and reports validation TP/TN/FP/FN-derived metrics (FPR, F1, etc.).
    """
    selected_clients = {cid: all_clients[cid] for cid in selected_client_ids if cid in all_clients}
    if not selected_clients:
        raise ValueError("No overlapping clients between selection and partition.")

    algos = algos or ["DQN", "PPO", "A2C"]

    feature_cols = resolve_feature_columns(selected_clients)
    device_train, device_val, _device_test, device_meta, _scaler = build_scaled_device_splits(
        selected_clients,
        feature_cols,
        train_frac=train_frac,
        val_frac=val_frac,
    )

    out_dir = REPO_ROOT / "model" / "drl" / "federated_run"
    fog_results: List[Dict[str, Any]] = []

    for algo_name in algos:
        for fog_id in sorted(fog_map.keys()):
            cids = [c for c in fog_map[fog_id] if c in device_train]
            if not cids:
                fog_results.append(
                    {
                        "algo": str(algo_name).upper(),
                        "fog_id": fog_id,
                        "skipped": True,
                        "reason": "no clients after filter",
                    }
                )
                if event_log:
                    event_log.emit(
                        "drl",
                        "fog_skipped",
                        algo=str(algo_name).upper(),
                        fog_id=fog_id,
                        reason="no clients after filter",
                    )
                continue
            if event_log:
                event_log.emit(
                    "drl",
                    "fog_train_started",
                    algo=str(algo_name).upper(),
                    fog_id=fog_id,
                    client_ids=list(cids),
                    total_timesteps=int(total_timesteps_per_fog),
                )
            fr = train_sb3_for_fog_clients(
                algo_name=str(algo_name),
                fog_id=fog_id,
                client_ids=cids,
                device_data_train=device_train,
                device_data_val=device_val,
                device_meta=device_meta,
                feature_cols=feature_cols,
                total_timesteps=total_timesteps_per_fog,
                seed=seed,
                window_size=window_size,
                max_steps_episode=max_steps_episode,
                eval_freq=eval_freq,
                model_dir=out_dir,
                event_log=event_log,
                reward_config=reward_config,
                device=device,
                metrics_eval_episodes=metrics_eval_episodes,
            )
            fog_results.append(fr)
            if event_log:
                event_log.emit(
                    "drl",
                    "fog_train_finished",
                    algo=str(algo_name).upper(),
                    fog_id=fog_id,
                    eval_best_mean_reward=fr.get("eval_best_mean_reward"),
                    eval_last_mean_reward=fr.get("eval_last_mean_reward"),
                    skipped=fr.get("skipped", False),
                )

    rc_used = reward_config or GatewayRewardConfig()
    summary = {
        "kind": "drl_gateway_after_hfl",
        "report_suffix": report_suffix,
        "algos": [str(a).upper() for a in algos],
        "n_feature_cols": len(feature_cols),
        "feature_cols": feature_cols,
        "reward_config": asdict(rc_used),
        "metrics_eval_episodes": metrics_eval_episodes,
        "fog_results": fog_results,
        "model_dir": str(out_dir),
    }

    REPORTS_FL.mkdir(parents=True, exist_ok=True)
    fname = (
        "drl_gateway_after_hfl.json"
        if not report_suffix
        else f"drl_gateway_after_hfl_{report_suffix}.json"
    )
    report_path = REPORTS_FL / fname
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    summary["report_path"] = str(report_path)
    return summary
