"""DRL gateway training without supervised federated-learning rounds.

Uses the same partition → client selection → fog map as HFL, then runs
``run_drl_gateway_after_fl`` only. Intended for Streamlit / thesis runs where
the contribution is DRL vs baselines, not FedAvg.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from federated.client.local_trainer import select_numeric_feature_columns
from federated.client.partition import (
    assign_clients_to_fogs,
    load_clean_dataframe,
    partition_by_src_ip,
)
from federated.drl_gateway.env import GatewayRewardConfig
from federated.monitoring.costs import CostTracker, total_wall_seconds
from federated.monitoring.jsonl_events import JsonlEventLogger
from federated.orchestration.hfl_simulation import describe_selected_clients, select_useful_clients


def run_drl_gateway_only(
    *,
    min_flows: int = 300,
    n_fogs: int = 2,
    max_clients: int = 8,
    mode: str = "realistic",
    min_pos: int = 50,
    min_neg: int = 50,
    semi_min_pos: int = 10,
    semi_min_neg: int = 10,
    drl_total_timesteps_per_fog: int = 25_000,
    drl_window_size: int = 10,
    drl_max_steps_episode: int = 2000,
    drl_eval_freq: int = 10_000,
    drl_seed: int = 42,
    drl_algos: Optional[List[str]] = None,
    drl_reward_config: Optional[GatewayRewardConfig] = None,
    drl_metrics_eval_episodes: Optional[int] = None,
    drl_report_suffix: Optional[str] = None,
    event_log: Optional[JsonlEventLogger] = None,
) -> Dict[str, Any]:
    if n_fogs < 1:
        raise ValueError("n_fogs must be >= 1")

    costs = CostTracker()

    with costs.phase("load_clean_csv"):
        df = load_clean_dataframe()
    if event_log:
        event_log.emit("dataset", "loaded", n_rows=len(df))

    with costs.phase("partition_by_src_ip"):
        all_clients = partition_by_src_ip(df, min_flows=min_flows)

    if not all_clients:
        raise ValueError("No clients available after partitioning. Try lowering min_flows.")

    selected_client_ids = select_useful_clients(
        all_clients,
        max_clients=max_clients,
        mode=mode,
        min_pos=min_pos,
        min_neg=min_neg,
        semi_min_pos=semi_min_pos,
        semi_min_neg=semi_min_neg,
    )
    if not selected_client_ids:
        raise ValueError("No useful clients were selected.")

    if event_log:
        event_log.emit(
            "partition",
            "clients_selected",
            mode=mode,
            n_partitioned=len(all_clients),
            selected_client_ids=list(selected_client_ids),
        )

    selected_client_profiles = describe_selected_clients(all_clients, list(selected_client_ids))
    global_feature_cols = select_numeric_feature_columns(df)

    with costs.phase("assign_clients_to_fogs"):
        fog_map = assign_clients_to_fogs(selected_client_ids, n_fogs=n_fogs)

    if event_log:
        event_log.emit(
            "topology",
            "fog_assignment",
            n_fogs=n_fogs,
            fog_assignment={str(k): v for k, v in fog_map.items()},
        )

    wall = costs.snapshot()["wall_time_seconds"]
    costs.record_note("total_wall_seconds_setup", round(total_wall_seconds(wall), 6))
    costs.record_note("n_selected_clients", len(selected_client_ids))
    costs.record_note("n_fogs", n_fogs)

    summary: Dict[str, Any] = {
        "pipeline": "drl_gateway_only",
        "n_rows_dataset": len(df),
        "n_selected_clients": len(selected_client_ids),
        "selected_client_ids": list(selected_client_ids),
        "selected_client_profiles": selected_client_profiles,
        "n_fogs": n_fogs,
        "fog_assignment": {str(k): v for k, v in fog_map.items()},
        "global_feature_dim": len(global_feature_cols),
        "experiment_mode": mode,
        "min_pos_threshold": min_pos,
        "min_neg_threshold": min_neg,
        "semi_min_pos_threshold": semi_min_pos,
        "semi_min_neg_threshold": semi_min_neg,
        "costs": costs.snapshot(),
    }

    from federated.drl_gateway.pipeline import run_drl_gateway_after_fl

    if event_log:
        event_log.emit("drl", "phase_started", mode=mode, note="no_supervised_fl")
    summary["drl_gateway"] = run_drl_gateway_after_fl(
        all_clients=all_clients,
        selected_client_ids=list(selected_client_ids),
        fog_map=fog_map,
        total_timesteps_per_fog=int(drl_total_timesteps_per_fog),
        window_size=int(drl_window_size),
        max_steps_episode=int(drl_max_steps_episode),
        seed=int(drl_seed),
        eval_freq=int(drl_eval_freq),
        algos=drl_algos,
        report_suffix=str(drl_report_suffix) if drl_report_suffix else f"drl_only_{mode}",
        event_log=event_log,
        device="auto",
        reward_config=drl_reward_config,
        metrics_eval_episodes=drl_metrics_eval_episodes,
    )
    if event_log:
        event_log.emit("drl", "phase_finished", mode=mode)

    if event_log:
        event_log.emit("run", "complete", pipeline="drl_gateway_only", experiment_mode=mode)

    return {"summary": summary, "report_path": None}
