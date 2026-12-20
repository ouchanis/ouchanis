"""HFL simulation entrypoints.

This version keeps the smoke-test idea,
and adds a supervised HFL training loop with:
- smarter client selection
- true federated rounds (global model reused each round)
- final global-model test evaluation
- JSON reporting
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from statistics import mode
from typing import Any, Dict, List

import numpy as np

from federated.aggregation.fedavg import fedavg_vectors, try_fedavg_torch_state_dicts
from federated.client.local_trainer import (
    LocalTrainResult,
    build_client_test_bundle,
    evaluate_state_dict_on_test_bundle,
    select_numeric_feature_columns,
    train_one_client,
)
from federated.client.partition import (
    assign_clients_to_fogs,
    load_clean_dataframe,
    partition_by_src_ip,
)
from federated.drl_gateway.env import GatewayRewardConfig
from federated.drl_gateway.fl_dqn_defaults import default_fl_reward_config, sb3_algo_from_local_model
from federated.monitoring.costs import CostTracker, total_wall_seconds
from federated.orchestration.iot_profiles import (
    IOT_DEFAULT_MIN_ACTIVE_CLIENTS,
    build_iot_client_metadata,
    ensure_min_active_clients,
    sample_active_clients,
)
from federated.paths import REPORTS_FL

# Stable-Baselines3 federated RL tags (FedAvg on ``policy.state_dict()``).
FED_DRL_LOCAL_MODELS = frozenset({"drl_dqn", "drl_ppo", "drl_a2c"})

# Supervised sequence local trainers (FedAvg on ``state_dict``). Share
# the same client dispatch, reporting fields, and gradient-clipping path.
FED_SEQUENCE_LOCAL_MODELS = frozenset({"lstm", "gru"})

# Supervised tabular local trainer (FedAvg on ``state_dict``).
FED_TABULAR_LOCAL_MODELS = frozenset({"mlp"})

# Union of supervised local trainers (everything that goes through
# ``train_one_client`` in :mod:`federated.client.local_trainer`).
FED_SUPERVISED_LOCAL_MODELS = FED_TABULAR_LOCAL_MODELS | FED_SEQUENCE_LOCAL_MODELS

CLUSTER_STRATEGIES = frozenset({"none", "profile"})
CLIENT_PROFILE_ORDER = ("mixed", "malicious_only", "benign_only")


def _sequence_head_key(name: str, local_model: str) -> bool:
    """Return True for the client-personalized sequence classifier head."""
    lm = str(local_model).lower().strip()
    return lm in FED_SEQUENCE_LOCAL_MODELS and str(name).startswith("fc.")


def _shared_state_dict_only(state_dict: Dict[str, Any], local_model: str) -> Dict[str, Any]:
    """Drop personalized-head keys before FedAvg."""
    return {
        k: v
        for k, v in state_dict.items()
        if not _sequence_head_key(k, local_model)
    }


def _merge_shared_with_personal_head(
    shared_state_dict: Dict[str, Any] | None,
    personal_state_dict: Dict[str, Any] | None,
    local_model: str,
) -> Dict[str, Any] | None:
    """Overlay global shared parameters onto a client's private head snapshot."""
    if shared_state_dict is None:
        return personal_state_dict
    if personal_state_dict is None:
        return None
    merged = {k: v for k, v in personal_state_dict.items()}
    for k, v in shared_state_dict.items():
        if not _sequence_head_key(k, local_model):
            merged[k] = v
    return merged


def _format_float_tag(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def _stable_seed_offset(value: str, modulo: int = 9973) -> int:
    """Deterministic process-independent seed offset for client IDs."""
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(modulo)


def _summarize_per_client_test_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro, weighted, and count-based summary for per-client test metric rows."""
    if not rows:
        return {
            "macro_test_accuracy": 0.0,
            "macro_test_f1": 0.0,
            "weighted_test_accuracy": 0.0,
            "weighted_test_f1": 0.0,
        }
    total_test_samples = sum(float(m["n_test_samples"]) for m in rows)
    out: dict[str, Any] = {}

    def add_weighted_metric(source_key: str, summary_name: str) -> None:
        vals = [
            (float(m[source_key]), float(m["n_test_samples"]))
            for m in rows
            if source_key in m and np.isfinite(float(m[source_key]))
        ]
        if not vals:
            return
        out[f"macro_{summary_name}"] = float(sum(v for v, _w in vals) / len(vals))
        out[f"weighted_{summary_name}"] = float(
            sum(v * w for v, w in vals) / max(sum(w for _v, w in vals), 1.0)
        )

    from federated.drl_gateway.evaluate import COUNTS_METRIC_KEYS

    for metric in COUNTS_METRIC_KEYS:
        add_weighted_metric(f"test_{metric}", f"test_{metric}")
    # Pick up any optional probabilistic metrics that the local trainer
    # happens to produce (RF-only at the moment, but the contract is
    # keep-everything-prefixed-with-test_).
    for metric in ("roc_auc", "average_precision"):
        add_weighted_metric(f"test_{metric}", f"test_{metric}")

    for metric in (
        "observe_action_rate",
        "mean_observe_before_decision",
        "mean_episode_reward",
    ):
        add_weighted_metric(metric, metric)

    for key in (
        "tp",
        "tn",
        "fp",
        "fn",
        "test_pos_count",
        "pred_pos_count",
        "action_benign_count",
        "action_malicious_count",
        "action_observe_count",
    ):
        if any(key in m for m in rows):
            out[f"total_{key}"] = int(sum(int(m.get(key, 0)) for m in rows))

    if all(k in out for k in ("total_tp", "total_tn", "total_fp", "total_fn")):
        counts = {
            "TP": int(out["total_tp"]),
            "TN": int(out["total_tn"]),
            "FP": int(out["total_fp"]),
            "FN": int(out["total_fn"]),
        }
        from federated.drl_gateway.evaluate import classification_metrics_from_counts

        micro = classification_metrics_from_counts(counts)
        for key, value in micro.items():
            if np.isfinite(float(value)):
                out[f"micro_test_{key}"] = float(value)

    return out


def _improvement_tag(
    *,
    local_model: str,
    personalize_head: bool = False,
    pos_weight_cap: tuple[float, float] | None = None,
    cluster_strategy: str = "none",
    drl_reward_config: GatewayRewardConfig | None = None,
    drl_personalize_finetune_timesteps: int = 0,
    drl_augment_target_minority_frac: float = 0.0,
    selection_mode: str | None = None,
) -> str:
    """Stable report suffix for optional improvement experiments."""
    tags: list[str] = []
    lm = str(local_model).lower().strip()
    if personalize_head:
        tags.append("ph")
    if pos_weight_cap is not None:
        tags.append(
            "pwc"
            + _format_float_tag(pos_weight_cap[0])
            + "-"
            + _format_float_tag(pos_weight_cap[1])
        )
    if str(cluster_strategy).lower().strip() == "profile":
        tags.append("clprofile")
    if lm in FED_DRL_LOCAL_MODELS and drl_reward_config is not None:
        default_rc = default_fl_reward_config()
        if asdict(default_rc) != asdict(drl_reward_config):
            tags.append(
                "rew"
                f"c{_format_float_tag(drl_reward_config.correct_reward)}"
                f"_fp{_format_float_tag(drl_reward_config.false_positive_penalty)}"
                f"_fn{_format_float_tag(drl_reward_config.false_negative_penalty)}"
                f"_obs{_format_float_tag(drl_reward_config.observe_cost)}"
            )
    if lm in FED_DRL_LOCAL_MODELS and int(drl_personalize_finetune_timesteps) > 0:
        tags.append(f"pft{int(drl_personalize_finetune_timesteps)}")
    if lm in FED_DRL_LOCAL_MODELS and float(drl_augment_target_minority_frac) > 0.0:
        tags.append(f"augm{_format_float_tag(drl_augment_target_minority_frac)}")
    if str(selection_mode or "").lower().strip() == "realistic_balanced":
        tags.append("balsel")
    return "" if not tags else "_" + "_".join(tags)


def _hfl_report_basename(
    mode: str,
    aggregator: str,
    prox_mu: float,
    availability_profile: str,
    seed: int,
    rounds: int,
    min_active_clients: int,
    local_model: str = "mlp",
    extra_tag: str = "",
) -> str:
    if availability_profile == "iot_realistic":
        avail = f"_avail_iot_seed{int(seed)}_r{int(rounds)}_k{int(min_active_clients)}"
    else:
        # Full participation: include seed + rounds so multi-seed studies (and
        # different round budgets) never overwrite ``training_loop_<mode>.json``.
        avail = f"_seed{int(seed)}_r{int(rounds)}"
    lm = str(local_model).lower().strip()
    lm_tag = "" if lm == "mlp" else f"_lm_{lm}"
    exp_tag = str(extra_tag or "")
    if aggregator == "fedprox":
        mu_tag = f"{prox_mu:g}".replace(".", "p")
        return f"training_loop_{mode}{lm_tag}{exp_tag}_fedprox_mu{mu_tag}{avail}"
    return f"training_loop_{mode}{lm_tag}{exp_tag}{avail}"


def run_smoke_test(
    min_flows: int = 300,
    n_fogs: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    if n_fogs < 1:
        raise ValueError("n_fogs must be >= 1")

    costs = CostTracker()
    rng = np.random.default_rng(seed)

    with costs.phase("load_clean_csv"):
        df = load_clean_dataframe()

    with costs.phase("partition_by_src_ip"):
        clients = partition_by_src_ip(df, min_flows=min_flows)
        client_ids = list(clients.keys())

    with costs.phase("assign_clients_to_fogs"):
        fog_map = assign_clients_to_fogs(client_ids, n_fogs=n_fogs)

    dim = 5
    client_vectors: Dict[str, np.ndarray] = {}
    client_weights: Dict[str, float] = {}

    with costs.phase("build_client_vectors"):
        for cid in client_ids:
            n_rows = len(clients[cid])
            client_vectors[cid] = rng.standard_normal(dim)
            client_weights[cid] = float(n_rows)

    costs.pickle_payload_bytes("all_client_updates", list(client_vectors.values()))

    fog_vectors: List[np.ndarray] = []
    fog_sample_weights: List[float] = []

    with costs.phase("fog_aggregation_fedavg"):
        for fog_id in sorted(fog_map.keys()):
            cids = fog_map[fog_id]
            vecs = [client_vectors[c] for c in cids]
            ws = [client_weights[c] for c in cids]
            fv = fedavg_vectors(vecs, ws)
            fog_vectors.append(fv)
            fog_sample_weights.append(float(sum(ws)))

    costs.pickle_payload_bytes("fog_updates_to_cloud", fog_vectors)

    with costs.phase("cloud_aggregation_fedavg"):
        global_vec = fedavg_vectors(fog_vectors, fog_sample_weights)

    costs.pickle_payload_bytes("global_broadcast", global_vec)
    costs.record_note("n_fogs", n_fogs)
    costs.record_note("n_clients", len(client_ids))
    costs.record_note(
        "interpretation",
        "Single fog: fog step aggregates all clients; cloud step merges fog models (trivial if one fog).",
    )

    wall = costs.snapshot()["wall_time_seconds"]
    costs.record_note("total_wall_seconds_all_phases", round(total_wall_seconds(wall), 6))

    REPORTS_FL.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_rows_dataset": len(df),
        "n_clients": len(client_ids),
        "n_fogs": n_fogs,
        "fog_assignment": {str(k): v for k, v in fog_map.items()},
        "fedavg_toy_dim": dim,
        "fedavg_toy_global_mean_first_component": float(global_vec[0]),
        "costs": costs.snapshot(),
    }

    out_path = REPORTS_FL / "smoke_test.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {"summary": summary, "report_path": str(out_path)}


def select_useful_clients(
    all_clients: dict,
    max_clients: int,
    mode: str = "controlled",
    min_pos: int = 50,
    min_neg: int = 50,
    semi_min_pos: int = 10,
    semi_min_neg: int = 10,
    one_class_to_mixed_ratio: float = 1.5,
) -> list[str]:
    """Pick a sub-cohort of partitioned clients for federated training.

    The four legacy modes are unchanged:

    - ``controlled`` / ``semi_controlled``: keep only clients that already
      contain enough positives AND negatives under the supplied thresholds.
    - ``realistic``: mixed clients first (sorted by best class balance),
      then malicious-only, then benign-only — up to ``max_clients`` total.

    The new ``realistic_balanced`` mode addresses the federated-DRL
    pathology documented in ``reports/phase4/client_traffic_stats.md``: on
    the per-IP partition the realistic top-8 cohort has 5 single-class
    malicious devices, 1 single-class benign device and only 2 mixed
    devices, so FedAvg over policy weights collapses to ``always classify
    malicious`` regardless of the aggregator. ``realistic_balanced`` keeps
    every available mixed client first and then *caps* the number of
    one-class clients at ``ceil(one_class_to_mixed_ratio * n_mixed_kept)``
    (split as evenly as possible between the two single-class buckets) so
    the cohort never has more degenerate-policy clients than meaningful
    ones. The default ratio of ``1.5`` keeps the cohort behaviourally close
    to the original ``realistic`` cohort (still majority single-class) but
    leaves enough mixed-client signal in FedAvg for non-degenerate updates.
    Pass ``one_class_to_mixed_ratio=0.0`` to drop one-class clients
    entirely.
    """
    client_stats = []

    for cid, df_client in all_clients.items():
        pos_count = int(df_client["label"].sum())
        total = len(df_client)
        neg_count = total - pos_count

        client_stats.append(
            {
                "client_id": cid,
                "total": total,
                "pos_count": pos_count,
                "neg_count": neg_count,
            }
        )

    # Strict controlled: enough positives and enough negatives
    controlled_clients = [
        c for c in client_stats
        if c["pos_count"] >= min_pos and c["neg_count"] >= min_neg
    ]

    # Semi-controlled: both classes exist with softer thresholds
    semi_controlled_clients = [
        c for c in client_stats
        if c["pos_count"] >= semi_min_pos and c["neg_count"] >= semi_min_neg
    ]

    # Realistic groups
    mixed_clients = [
        c for c in client_stats
        if c["pos_count"] >= 3 and c["neg_count"] >= 3
    ]
    malicious_only_clients = [
        c for c in client_stats
        if c["pos_count"] > 0 and c["neg_count"] == 0
    ]
    benign_only_clients = [
        c for c in client_stats
        if c["neg_count"] > 0 and c["pos_count"] == 0
    ]

    # Sorting
    controlled_clients = sorted(
        controlled_clients,
        key=lambda x: (abs(x["pos_count"] - x["neg_count"]), -x["total"])
    )

    semi_controlled_clients = sorted(
        semi_controlled_clients,
        key=lambda x: (abs(x["pos_count"] - x["neg_count"]), -x["total"])
    )

    mixed_clients = sorted(
        mixed_clients,
        key=lambda x: (abs(x["pos_count"] - x["neg_count"]), -x["total"])
    )

    malicious_only_clients = sorted(
        malicious_only_clients,
        key=lambda x: x["pos_count"],
        reverse=True
    )

    benign_only_clients = sorted(
        benign_only_clients,
        key=lambda x: x["neg_count"],
        reverse=True
    )

    if mode == "controlled":
        ordered = controlled_clients
    elif mode == "semi_controlled":
        ordered = semi_controlled_clients
    elif mode == "realistic":
        ordered = mixed_clients + malicious_only_clients + benign_only_clients
    elif mode == "realistic_balanced":
        cap = int(max(0, max_clients))
        # Reserve every available mixed client first (up to the budget).
        kept_mixed = mixed_clients[:cap]
        n_mixed = len(kept_mixed)
        remaining = cap - n_mixed
        if remaining <= 0 or n_mixed == 0:
            ordered = list(kept_mixed)
        else:
            # Cap on one-class clients: ratio * n_mixed, split between the
            # two single-class buckets as evenly as possible (prefer
            # malicious-only when an odd budget can't be split evenly,
            # because the cohort almost always has more malicious-only
            # devices to choose from than benign-only ones).
            ratio = max(0.0, float(one_class_to_mixed_ratio))
            one_class_budget = int(min(remaining, int(np.ceil(ratio * n_mixed))))
            n_mal_target = one_class_budget // 2 + one_class_budget % 2
            n_ben_target = one_class_budget // 2
            kept_mal = malicious_only_clients[:n_mal_target]
            kept_ben = benign_only_clients[:n_ben_target]
            kept_mal_short = max(0, n_mal_target - len(kept_mal))
            kept_ben_short = max(0, n_ben_target - len(kept_ben))
            if kept_mal_short > 0 and len(benign_only_clients) > len(kept_ben):
                kept_ben = benign_only_clients[: len(kept_ben) + kept_mal_short]
            if kept_ben_short > 0 and len(malicious_only_clients) > len(kept_mal):
                kept_mal = malicious_only_clients[: len(kept_mal) + kept_ben_short]
            ordered = list(kept_mixed) + list(kept_mal) + list(kept_ben)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return [x["client_id"] for x in ordered[:max_clients]]


def describe_selected_clients(
    all_clients: dict,
    selected_client_ids: list[str],
) -> dict[str, dict[str, Any]]:
    selected_client_profiles: dict[str, dict[str, Any]] = {}

    for cid in selected_client_ids:
        df_client = all_clients[cid]
        pos_count = int(df_client["label"].sum())
        total = len(df_client)
        neg_count = total - pos_count

        if pos_count == 0:
            profile = "benign_only"
        elif neg_count == 0:
            profile = "malicious_only"
        else:
            profile = "mixed"

        selected_client_profiles[cid] = {
            "total": total,
            "pos_count": pos_count,
            "neg_count": neg_count,
            "profile": profile,
        }

    return selected_client_profiles


def _deterministic_enabled() -> bool:
    """Whether to enable cuDNN deterministic mode (default) or favour speed.

    Reproducibility is the project default, but cuDNN-deterministic kills
    LSTM/GRU throughput on Kaggle GPUs (the cuDNN autotuner can't pick the
    fastest algorithm and bf16/TF32 fast paths are disabled). Users who
    care about runtime more than bit-exact reproducibility can set
    ``FL_DETERMINISTIC=0`` to free cuDNN. The model init is still seeded;
    only kernel selection / non-deterministic ops are allowed.
    """
    import os

    flag = os.environ.get("FL_DETERMINISTIC", "1").strip().lower()
    return flag not in {"0", "false", "no", "off"}


def _set_global_seeds(seed: int) -> None:
    """Pin every common RNG so HFL runs are reproducible per (seed, config).

    This covers Python, NumPy and PyTorch (CPU + CUDA). When
    ``FL_DETERMINISTIC`` is unset (default), cuDNN is also pinned to its
    deterministic codepath so two re-runs with the same seed produce the
    same weights bit-for-bit. With a small tabular MLP the deterministic-mode
    cost is negligible, but for LSTM/GRU on a GPU it is **significant**
    (the cuDNN autotuner is disabled and TF32 fast paths are off). Export
    ``FL_DETERMINISTIC=0`` before launching to keep the run only
    seed-reproducible (init + data order) and let cuDNN pick the fastest
    algorithm at run time — this is the right setting for Kaggle GPU
    notebooks where wall-clock is the binding constraint.
    """
    import os
    import random

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if _deterministic_enabled():
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
            # Required by torch.use_deterministic_algorithms when CUDA is in use.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
        else:
            # Fast path: let cuDNN autotune and use non-deterministic kernels.
            try:
                torch.backends.cudnn.deterministic = False
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass
            try:
                torch.use_deterministic_algorithms(False)
            except Exception:
                pass
            print(
                "[hfl] FL_DETERMINISTIC=0: cuDNN autotune ON, "
                "benchmark=True (faster on GPU, run is only seed-reproducible).",
                flush=True,
            )
    except Exception:
        # Torch optional: numpy / random already seeded above.
        pass


def _round_pooled_test_counts(
    *,
    enabled: bool,
    use_clustered_fl: bool,
    local_model_kind: str,
    global_state_dict: Dict[str, Any] | None,
    drl_device_val: Dict[str, Any] | None,
    drl_device_meta: Dict[str, Dict[str, Any]] | None,
    global_feature_cols: List[str],
    selected_client_ids: List[str],
    slot_by_client: Dict[str, int],
    n_fed_slots: int,
    drl_window_size: int,
    drl_max_steps_episode: int,
    drl_eval_episodes: int,
    device: str,
    seed: int,
    reward_config: GatewayRewardConfig | None,
) -> Dict[str, int] | None:
    """Pooled test counts of the averaged policy after one round.

    Recorded only for plain FedAvg of a DRL policy. Clustered aggregation
    evaluates a different state dict per client, so a single pooled count
    would not be the collapse curve. Returns None when the curve is off
    or this round has no broadcast weights yet.
    """
    if not enabled or use_clustered_fl:
        return None
    if local_model_kind not in FED_DRL_LOCAL_MODELS:
        return None
    if global_state_dict is None or drl_device_val is None or drl_device_meta is None:
        return None
    from federated.drl_gateway.evaluate import evaluate_sb3_fedavg_policy_on_clients
    from federated.drl_gateway.fl_dqn_defaults import sb3_algo_from_local_model
    from federated.revision_protocol import pooled_counts

    rows = evaluate_sb3_fedavg_policy_on_clients(
        global_state_dict,
        device_data_val=drl_device_val,
        device_meta=drl_device_meta,
        feature_cols=list(global_feature_cols),
        client_ids=list(selected_client_ids),
        slot_by_client=slot_by_client,
        n_slots=int(n_fed_slots),
        algo_name=sb3_algo_from_local_model(local_model_kind),
        window_size=drl_window_size,
        max_steps_episode=drl_max_steps_episode,
        n_episodes=drl_eval_episodes,
        device=device,
        seed=seed,
        reward_config=reward_config,
        local_finetune_timesteps=0,
    )
    return pooled_counts(rows)


def run_training_loop(
    min_flows: int = 300,
    n_fogs: int = 1,
    max_clients: int = 8,
    local_epochs: int = 2,
    rounds: int = 3,
    learning_rate: float = 1e-3,
    batch_size: int = 128,
    device: str = "cpu",
    mode: str = "controlled",
    min_pos: int = 50,
    min_neg: int = 50,
    semi_min_pos: int = 10,
    semi_min_neg: int = 10,
    aggregator: str = "fedavg",
    prox_mu: float = 0.0,
    seed: int = 42,
    availability_profile: str = "none",
    min_active_clients: int | None = None,
    local_model: str = "mlp",
    seq_len: int = 10,
    lstm_hidden_size: int = 64,
    lstm_num_layers: int = 1,
    seq_grad_clip: float = 0.0,
    pos_weight_cap: tuple[float, float] | None = None,
    personalize_head: bool = False,
    cluster_strategy: str = "none",
    drl_local_timesteps: int = 12_000,
    drl_window_size: int = 10,
    drl_max_steps_episode: int = 2000,
    drl_eval_episodes: int = 12,
    drl_reward_config: GatewayRewardConfig | None = None,
    drl_best_local_baseline: bool = True,
    drl_personalize_finetune_timesteps: int = 0,
    drl_augment_target_minority_frac: float = 0.0,
    drl_augment_max_rows: int = 5000,
    drl_augment_pool_scope: str = "fog",
    one_class_to_mixed_ratio: float = 1.5,
    log_round_test_counts: bool = False,
    log_state_dependence: bool = False,
    collapse_client_ids: List[str] | None = None,
) -> Dict[str, Any]:
    """Supervised HFL loop with final global-model test evaluation.

    ``aggregator`` selects the federated strategy:
      - ``"fedavg"``: clients minimise the supervised loss only (default).
      - ``"fedprox"``: clients add ``(mu/2) * ||w - w_global||^2`` to their
        loss; the cloud / fog still average state dicts with FedAvg. Set
        ``prox_mu`` to a positive value (typical range 1e-3 .. 1.0).

    When ``availability_profile="none"`` (full participation), the basename
    includes ``_seed<seed>_r<rounds>`` so multi-seed matrices do not overwrite a
    single ``training_loop_<mode>.json``.

    When ``availability_profile="iot_realistic"``, the basename also
    includes ``_avail_iot_seed<seed>_r<rounds>_k<min>`` so different round counts,
    participation floors, and seeds do not overwrite each other.

    When ``availability_profile="iot_realistic"``, ``min_active_clients`` defaults
    to ``IOT_DEFAULT_MIN_ACTIVE_CLIENTS`` (3): if the Bernoulli draw activates
    fewer devices, inactive clients are added at random until the floor is met
    (capped at the cohort size). Set to ``1`` for pure Bernoulli partial
    participation. Ignored when profile is ``none``.

    ``local_model`` selects the client-side parametric model (FedAvg-compatible):
      - ``"mlp"`` (default): tabular MLP on single flows.
      - ``"lstm"`` / ``"gru"``: recurrent sequence trainer on sliding windows
        of length ``seq_len``. Gradient clipping is **opt-in** via
        ``seq_grad_clip > 0`` (Phase-4 calibration found ``1.0`` net-negative
        on realistic per-IP partitions vs. no clipping at the same round
        count). Class imbalance is handled exclusively by the
        ``BCEWithLogitsLoss(pos_weight=...)`` already applied to all
        supervised local trainers. ``pos_weight_cap`` can clamp extreme
        per-client values as an opt-in robustness ablation.
      - ``"drl_dqn"``, ``"drl_ppo"``, ``"drl_a2c"``: Stable-Baselines3 RL on the gateway
        env with a **padded** device one-hot; FedAvg on **policy** weights only.
        Requires ``pip install stable-baselines3``. FedProx is not combined with
        these modes. **Random Forest** is not supported (no ``state_dict`` to average).
        ``drl_best_local_baseline=True`` evaluates the final round's last local
        policies and records the best one as a policy-averaging sanity check.
        ``drl_personalize_finetune_timesteps>0`` enables personalized FL+RL
        evaluation: each client briefly fine-tunes the FedAvg policy on its
        own train split before metrics are computed. This is the single most
        effective mitigation for policy-averaging client drift on non-IID
        per-IP gateway data (the FedAvg contract upstream is unchanged).

    ``personalize_head=True`` is available for sequence trainers only. It
    averages the recurrent encoder globally while keeping each client's
    ``fc.*`` classifier head private, then evaluates each client with the
    shared encoder plus its own head.

    ``cluster_strategy="profile"`` trains separate supervised global models
    for the selected-client behavior profiles (``mixed``,
    ``malicious_only``, ``benign_only``). Each client receives and evaluates
    the model for its own profile, which avoids averaging one-class devices
    into a single global objective.

    ``drl_augment_target_minority_frac`` enables the Phase-5 single-class
    client mitigation for federated DRL only. When > 0 (typical ``0.3``-
    ``0.5``), each one-class / heavily-skewed client's local training
    gateway gets a *second* :class:`~federated.drl_gateway.env.IoTDevice`
    streaming a stratified minority-class sample drawn from the augment
    pool (``drl_augment_pool_scope='fog'`` for fog-scoped, ``'cohort'`` for
    the full selected cohort). The federated client-slot one-hot is
    unchanged so FedAvg upstream is preserved — only the local training
    distribution becomes diverse enough to avoid the
    ``always-classify-malicious`` collapse on the realistic per-IP partition
    (where 5/8 selected clients have 100% attack traffic). Per-client val /
    test evaluation is *not* augmented.

    ``one_class_to_mixed_ratio`` is consumed only by
    ``mode='realistic_balanced'`` (caps single-class clients at
    ``ratio * n_mixed``); ignored otherwise.
    """

    if n_fogs < 1:
        raise ValueError("n_fogs must be >= 1")
    if rounds < 1:
        raise ValueError("rounds must be >= 1")

    aggregator = aggregator.lower().strip()
    if aggregator not in {"fedavg", "fedprox"}:
        raise ValueError(f"aggregator must be 'fedavg' or 'fedprox', got {aggregator!r}")
    if aggregator == "fedprox" and prox_mu <= 0.0:
        raise ValueError("aggregator='fedprox' requires prox_mu > 0 (e.g. 0.01).")
    if aggregator == "fedavg":
        prox_mu = 0.0

    local_model_kind = str(local_model).lower().strip()
    if local_model_kind not in {*FED_SUPERVISED_LOCAL_MODELS, *FED_DRL_LOCAL_MODELS}:
        valid = ", ".join(
            sorted({*FED_SUPERVISED_LOCAL_MODELS, *FED_DRL_LOCAL_MODELS})
        )
        raise ValueError(
            f"local_model must be one of {{{valid}}}, got {local_model!r}"
        )
    # FedProx keeps FedAvg at the cloud. The proximal term is client-side.
    # DRL uses the same flag: aggregator='fedprox' and prox_mu > 0.
    personalize_head = bool(personalize_head)
    if personalize_head and local_model_kind not in FED_SEQUENCE_LOCAL_MODELS:
        raise ValueError("personalize_head=True is supported only for local_model='lstm' or 'gru'.")

    cluster_strategy = str(cluster_strategy).lower().strip()
    if cluster_strategy not in CLUSTER_STRATEGIES:
        raise ValueError(
            "cluster_strategy must be one of "
            f"{sorted(CLUSTER_STRATEGIES)}, got {cluster_strategy!r}."
        )
    # Profile clustering is supported for *both* supervised (LSTM / GRU / MLP)
    # and federated DRL (DQN / PPO / A2C). For DRL, each profile cluster keeps
    # its own averaged policy state dict; clients receive (and contribute to)
    # only their cluster's policy. This is the FL+RL analogue of the supervised
    # cluster-FL pass that lifted federated GRU macro F1 from 0.60 to 0.87.
    use_clustered_fl = cluster_strategy != "none"

    if pos_weight_cap is not None:
        lo, hi = float(pos_weight_cap[0]), float(pos_weight_cap[1])
        if lo <= 0.0 or hi <= 0.0 or lo > hi:
            raise ValueError("pos_weight_cap must be positive and ordered as (min, max).")
        pos_weight_cap = (lo, hi)
    effective_drl_reward_config = (
        (drl_reward_config or default_fl_reward_config())
        if local_model_kind in FED_DRL_LOCAL_MODELS
        else None
    )

    availability_profile = availability_profile.lower().strip()
    if availability_profile not in {"none", "iot_realistic"}:
        raise ValueError(
            f"availability_profile must be 'none' or 'iot_realistic', got {availability_profile!r}"
        )

    drl_augment_pool_scope = str(drl_augment_pool_scope).lower().strip()
    if drl_augment_pool_scope not in {"fog", "cohort"}:
        raise ValueError(
            "drl_augment_pool_scope must be 'fog' or 'cohort', got "
            f"{drl_augment_pool_scope!r}."
        )
    if float(drl_augment_target_minority_frac) < 0.0 or float(drl_augment_target_minority_frac) >= 1.0:
        raise ValueError(
            "drl_augment_target_minority_frac must be in [0.0, 1.0); got "
            f"{drl_augment_target_minority_frac!r}."
        )
    if (
        float(drl_augment_target_minority_frac) > 0.0
        and local_model_kind not in FED_DRL_LOCAL_MODELS
    ):
        raise ValueError(
            "drl_augment_target_minority_frac > 0 requires local_model in "
            f"{{drl_dqn, drl_ppo, drl_a2c}}, got {local_model_kind!r}."
        )

    eff_min_active = min_active_clients
    if eff_min_active is None:
        eff_min_active = IOT_DEFAULT_MIN_ACTIVE_CLIENTS if availability_profile == "iot_realistic" else 1
    eff_min_active = max(1, int(eff_min_active))

    _set_global_seeds(int(seed))

    costs = CostTracker()
    global_state_dict = None
    cluster_state_dicts: Dict[str, Dict[str, Any]] = {}
    client_personal_state_dicts: Dict[str, Dict[str, Any]] = {}
    fallback_personal_state_dict: Dict[str, Any] | None = None

    with costs.phase("load_clean_csv"):
        df = load_clean_dataframe()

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
        one_class_to_mixed_ratio=float(one_class_to_mixed_ratio),
    )
    if not selected_client_ids:
        raise ValueError("No useful clients were selected for HFL training.")

    if availability_profile == "none":
        eff_min_active = 1
    else:
        eff_min_active = min(eff_min_active, len(selected_client_ids))

    selected_clients = {cid: all_clients[cid] for cid in selected_client_ids}
    # Collapse happens after selection. Selecting on the collapsed labels
    # would change the cohort, which is the M1 confound this sweep avoids.
    collapse_ids = [str(cid) for cid in (collapse_client_ids or [])]
    unknown_collapse = sorted(set(collapse_ids) - set(selected_client_ids))
    if unknown_collapse:
        raise ValueError(
            "collapse_client_ids are not in the selected pool: "
            + ", ".join(unknown_collapse)
        )
    if collapse_ids:
        from federated.skew import collapse_to_majority

        selected_clients = {
            cid: collapse_to_majority(frame) if cid in set(collapse_ids) else frame
            for cid, frame in selected_clients.items()
        }
    selected_client_profiles = describe_selected_clients(selected_clients, selected_client_ids)
    client_cluster_by_id = {
        cid: (
            str(selected_client_profiles[cid]["profile"])
            if use_clustered_fl
            else "global"
        )
        for cid in selected_client_ids
    }
    cluster_labels = (
        [
            p
            for p in CLIENT_PROFILE_ORDER
            if p in set(client_cluster_by_id.values())
        ]
        if use_clustered_fl
        else ["global"]
    )
    cluster_sample_weights = {
        cluster: float(
            sum(
                int(selected_client_profiles[cid]["total"])
                for cid in selected_client_ids
                if client_cluster_by_id[cid] == cluster
            )
        )
        for cluster in cluster_labels
    }

    sorted_ids = sorted(selected_client_ids)
    slot_by_client: Dict[str, int] = {cid: i for i, cid in enumerate(sorted_ids)}
    n_fed_slots = len(sorted_ids)

    drl_device_train: Dict[str, Any] | None = None
    drl_device_val: Dict[str, Any] | None = None
    drl_device_meta: Dict[str, Dict[str, Any]] | None = None
    drl_last_local_policy_state_dicts: Dict[str, Dict[str, Any]] = {}

    if local_model_kind in FED_DRL_LOCAL_MODELS:
        from federated.drl_gateway.prep import build_scaled_device_splits, resolve_feature_columns

        global_feature_cols = resolve_feature_columns(selected_clients)
        drl_device_train, drl_device_val, _drl_te, drl_device_meta, _drl_scaler = (
            build_scaled_device_splits(
                selected_clients,
                list(global_feature_cols),
                train_frac=0.7,
                val_frac=0.15,
            )
        )
        client_test_bundles: Dict[str, Any] = {}
    else:
        global_feature_cols = select_numeric_feature_columns(df)
        client_test_bundles = {
            cid: build_client_test_bundle(
                client_id=cid,
                df_client=selected_clients[cid],
                global_feature_cols=global_feature_cols,
            )
            for cid in selected_client_ids
        }

    with costs.phase("assign_clients_to_fogs"):
        fog_map = assign_clients_to_fogs(selected_client_ids, n_fogs=n_fogs)

    iot_client_metadata: Dict[str, dict[str, Any]] | None = None
    if availability_profile == "iot_realistic":
        iot_client_metadata = build_iot_client_metadata(selected_client_ids)

    # Phase-5 single-class client mitigation: precompute the per-client
    # augmentation pool used by the federated DRL local trainer. Scope
    # selects whether the augment pool is the focal client's *fog* (same
    # operational neighborhood — the default; matches "the gateway sees
    # neighbouring devices" framing) or the *full cohort* (every selected
    # client's train split). Empty for supervised runs and when the
    # augmentation knob is off.
    augment_pool_by_client: Dict[str, Dict[str, Any]] = {}
    if (
        local_model_kind in FED_DRL_LOCAL_MODELS
        and float(drl_augment_target_minority_frac) > 0.0
        and drl_device_train is not None
    ):
        if drl_augment_pool_scope == "fog":
            client_to_fog: Dict[str, int] = {}
            for fog_id, cids in fog_map.items():
                for c in cids:
                    client_to_fog[c] = int(fog_id)
            for cid in selected_client_ids:
                fid = client_to_fog.get(cid)
                augment_pool_by_client[cid] = {
                    other: drl_device_train[other]
                    for other in selected_client_ids
                    if other != cid
                    and client_to_fog.get(other) == fid
                    and other in drl_device_train
                }
        else:  # "cohort"
            cohort_pool = {
                other: drl_device_train[other]
                for other in selected_client_ids
                if other in drl_device_train
            }
            for cid in selected_client_ids:
                augment_pool_by_client[cid] = {
                    other: df for other, df in cohort_pool.items() if other != cid
                }

    round_logs: list[dict[str, Any]] = []
    probe_by_client: Dict[str, Any] = {}
    if (
        log_state_dependence
        and local_model_kind in FED_DRL_LOCAL_MODELS
        and drl_device_train is not None
    ):
        from federated.drl_gateway.state_dependence import build_probe_observations

        held_out = drl_device_val or {}
        for cid in selected_client_ids:
            frame = held_out.get(cid)
            if frame is None or len(frame) == 0:
                frame = drl_device_train.get(cid)
            probe_by_client[cid] = build_probe_observations(
                frame,
                global_feature_cols,
                window_size=int(drl_window_size),
                client_slot=int(slot_by_client[cid]),
                n_slots=int(n_fed_slots),
            )

    for round_idx in range(1, rounds + 1):
        bernoulli_active: list[str] = []
        if availability_profile == "iot_realistic" and iot_client_metadata is not None:
            bernoulli_active = sample_active_clients(
                round_idx,
                selected_client_ids,
                iot_client_metadata,
                int(seed),
            )
            active_client_ids = ensure_min_active_clients(
                bernoulli_active,
                selected_client_ids,
                eff_min_active,
                round_idx,
                int(seed),
            )
        else:
            bernoulli_active = list(selected_client_ids)
            active_client_ids = list(selected_client_ids)

        active_set = set(active_client_ids)
        inactive_client_ids = [c for c in selected_client_ids if c not in active_set]

        client_results = []
        client_state_dicts = []
        round_drl_extras: Dict[str, Dict[str, Any]] = {}

        with costs.phase(f"round_{round_idx}_client_training"):
            for cid in active_client_ids:
                if local_model_kind in FED_SUPERVISED_LOCAL_MODELS:
                    if use_clustered_fl:
                        base_supervised_state = (
                            cluster_state_dicts.get(client_cluster_by_id[cid])
                            or global_state_dict
                        )
                    else:
                        base_supervised_state = global_state_dict
                    initial_supervised_state = base_supervised_state
                    if personalize_head:
                        initial_supervised_state = _merge_shared_with_personal_head(
                            base_supervised_state,
                            client_personal_state_dicts.get(cid) or fallback_personal_state_dict,
                            local_model_kind,
                        )
                    result = train_one_client(
                        client_id=cid,
                        df_client=selected_clients[cid],
                        global_feature_cols=global_feature_cols,
                        initial_state_dict=initial_supervised_state,
                        local_epochs=local_epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        device=device,
                        prox_mu=prox_mu,
                        local_model=local_model_kind,
                        seq_len=int(seq_len),
                        lstm_hidden_size=int(lstm_hidden_size),
                        lstm_num_layers=int(lstm_num_layers),
                        seq_grad_clip=float(seq_grad_clip),
                        pos_weight_cap=pos_weight_cap,
                    )
                    if personalize_head:
                        client_personal_state_dicts[cid] = result.state_dict
                        fallback_personal_state_dict = result.state_dict
                else:
                    from federated.client.local_drl_fedavg import train_one_client_drl_from_local_model_tag

                    assert drl_device_train is not None and drl_device_meta is not None
                    if use_clustered_fl:
                        initial_drl_state = (
                            cluster_state_dicts.get(client_cluster_by_id[cid])
                            or global_state_dict
                        )
                    else:
                        initial_drl_state = global_state_dict
                    aug_pool_for_cid = augment_pool_by_client.get(cid)
                    dr = train_one_client_drl_from_local_model_tag(
                        local_model_kind,
                        cid,
                        drl_device_train,
                        drl_device_meta,
                        list(global_feature_cols),
                        client_slot=slot_by_client[cid],
                        n_client_slots=n_fed_slots,
                        initial_policy_state_dict=initial_drl_state,
                        device=device,
                        seed=int(seed) + round_idx * 1009 + _stable_seed_offset(cid),
                        total_timesteps=int(drl_local_timesteps),
                        window_size=int(drl_window_size),
                        max_steps_episode=int(drl_max_steps_episode),
                        reward_config=effective_drl_reward_config,
                        augment_train_pool=aug_pool_for_cid,
                        augment_target_minority_frac=float(
                            drl_augment_target_minority_frac
                        ),
                        augment_max_rows=int(drl_augment_max_rows),
                        prox_mu=float(prox_mu),
                    )
                    drl_last_local_policy_state_dicts[cid] = dr["state_dict"]
                    result = LocalTrainResult(
                        client_id=str(dr["client_id"]),
                        n_train_samples=int(dr["n_train_samples"]),
                        n_val_samples=0,
                        feature_names=list(global_feature_cols),
                        state_dict=dr["state_dict"],
                        train_loss_last_epoch=float("nan"),
                        val_loss=float("nan"),
                        val_accuracy=float("nan"),
                        val_f1=float("nan"),
                    )
                    round_drl_extras[cid] = {
                        "drl_augment_used": bool(dr.get("augment_used", False)),
                        "drl_augment_n_rows": int(dr.get("augment_n_rows", 0)),
                        "drl_augment_minority_frac_in_focal": dr.get(
                            "augment_minority_frac_in_focal"
                        ),
                    }
                client_results.append(result)
                client_state_dicts.append(
                    _shared_state_dict_only(result.state_dict, local_model_kind)
                    if personalize_head
                    else result.state_dict
                )

        costs.pickle_payload_bytes(
            f"round_{round_idx}_all_client_state_dicts",
            client_state_dicts,
        )

        state_dependence_rows: List[Dict[str, Any]] = []
        if probe_by_client and client_results:
            from federated.drl_gateway.state_dependence import (
                dependence_summary,
                score_client_policy,
            )

            algo_name = sb3_algo_from_local_model(local_model_kind)
            for result in client_results:
                cid = str(result.client_id)
                probe = probe_by_client.get(cid)
                if probe is None:
                    continue
                state_dependence_rows.append(
                    score_client_policy(
                        client_id=cid,
                        profile=str(selected_client_profiles[cid]["profile"]),
                        policy_state_dict=result.state_dict,
                        probe=probe,
                        algo=algo_name,
                        device=device,
                        seed=int(seed),
                    )
                )
        state_dependence_summary = (
            dependence_summary(state_dependence_rows) if state_dependence_rows else None
        )

        fog_state_dicts = []
        fog_weights = []
        fog_logs = []
        cluster_fog_updates: Dict[str, Dict[str, Any]] = {}
        cluster_logs = []

        with costs.phase(f"round_{round_idx}_fog_aggregation"):
            if use_clustered_fl:
                for cluster in cluster_labels:
                    cluster_fog_updates[cluster] = {
                        "state_dicts": [],
                        "weights": [],
                        "n_clients_trained": 0,
                    }
                    for fog_id in sorted(fog_map.keys()):
                        cids = [
                            cid
                            for cid in fog_map[fog_id]
                            if client_cluster_by_id[cid] == cluster
                        ]
                        fog_client_results = [r for r in client_results if r.client_id in cids]
                        if not fog_client_results:
                            continue

                        fog_weights_local = [
                            float(r.n_train_samples) ** 0.5
                            for r in fog_client_results
                        ]

                        fog_sd = try_fedavg_torch_state_dicts(
                            [
                                _shared_state_dict_only(r.state_dict, local_model_kind)
                                if personalize_head
                                else r.state_dict
                                for r in fog_client_results
                            ],
                            fog_weights_local,
                        )

                        fog_n = float(sum(fog_weights_local))
                        fog_state_dicts.append(fog_sd)
                        fog_weights.append(fog_n)
                        cluster_fog_updates[cluster]["state_dicts"].append(fog_sd)
                        cluster_fog_updates[cluster]["weights"].append(fog_n)
                        cluster_fog_updates[cluster]["n_clients_trained"] += len(
                            fog_client_results
                        )
                        fog_logs.append(
                            {
                                "fog_id": fog_id,
                                "cluster": cluster,
                                "client_ids": [r.client_id for r in fog_client_results],
                                "n_train_samples": int(fog_n),
                            }
                        )
            else:
                for fog_id in sorted(fog_map.keys()):
                    cids = fog_map[fog_id]
                    fog_client_results = [r for r in client_results if r.client_id in cids]
                    if not fog_client_results:
                        continue

                    fog_weights_local = [float(r.n_train_samples) ** 0.5 for r in fog_client_results]

                    fog_sd = try_fedavg_torch_state_dicts(
                        [
                            _shared_state_dict_only(r.state_dict, local_model_kind)
                            if personalize_head
                            else r.state_dict
                            for r in fog_client_results
                        ],
                        fog_weights_local,
                    )

                    fog_n = float(sum(fog_weights_local))

                    fog_state_dicts.append(fog_sd)
                    fog_weights.append(fog_n)
                    fog_logs.append(
                        {
                            "fog_id": fog_id,
                            "client_ids": cids,
                            "n_train_samples": int(fog_n),
                        }
                    )

        costs.pickle_payload_bytes(
            f"round_{round_idx}_fog_updates_to_cloud",
            fog_state_dicts,
        )

        with costs.phase(f"round_{round_idx}_cloud_aggregation"):
            if use_clustered_fl:
                for cluster in cluster_labels:
                    updates = cluster_fog_updates.get(cluster, {})
                    state_dicts = list(updates.get("state_dicts", []))
                    weights = list(updates.get("weights", []))
                    if state_dicts:
                        cluster_state_dicts[cluster] = try_fedavg_torch_state_dicts(
                            state_dicts,
                            weights,
                        )
                    cluster_logs.append(
                        {
                            "cluster": cluster,
                            "n_clients_trained": int(updates.get("n_clients_trained", 0)),
                            "n_fog_updates": len(state_dicts),
                            "state_updated": bool(state_dicts),
                            "state_available": cluster in cluster_state_dicts,
                        }
                    )
                available_clusters = [c for c in cluster_labels if c in cluster_state_dicts]
                if available_clusters:
                    global_state_dict = try_fedavg_torch_state_dicts(
                        [cluster_state_dicts[c] for c in available_clusters],
                        [cluster_sample_weights.get(c, 1.0) for c in available_clusters],
                    )
            elif fog_state_dicts:
                global_state_dict = try_fedavg_torch_state_dicts(fog_state_dicts, fog_weights)

        costs.pickle_payload_bytes(
            f"round_{round_idx}_global_broadcast",
            global_state_dict,
        )

        pooled_test_counts = _round_pooled_test_counts(
            enabled=bool(log_round_test_counts),
            use_clustered_fl=use_clustered_fl,
            local_model_kind=local_model_kind,
            global_state_dict=global_state_dict,
            drl_device_val=drl_device_val,
            drl_device_meta=drl_device_meta,
            global_feature_cols=global_feature_cols,
            selected_client_ids=selected_client_ids,
            slot_by_client=slot_by_client,
            n_fed_slots=n_fed_slots,
            drl_window_size=int(drl_window_size),
            drl_max_steps_episode=int(drl_max_steps_episode),
            drl_eval_episodes=int(drl_eval_episodes),
            device=device,
            seed=int(seed),
            reward_config=effective_drl_reward_config,
        )

        # Echo each round's headline numbers to stdout immediately. This is
        # the survival path for Kaggle / Colab runs whose kernel can die
        # before the final ``json.dump`` writes the report file — anything
        # printed here stays in the notebook log even if the working dir is
        # lost. ``flush=True`` matters because Kaggle buffers stdout.
        try:
            _round_msg = (
                f"[hfl] r{round_idx}/{rounds} "
                f"mode={mode} model={local_model_kind} "
                f"active={len(active_client_ids)}/{len(selected_client_ids)} "
                f"trained={len(client_results)}"
            )
            if client_results and local_model_kind in FED_SUPERVISED_LOCAL_MODELS:
                vf = [
                    float(r.val_f1)
                    for r in client_results
                    if r.val_f1 is not None and np.isfinite(float(r.val_f1))
                ]
                tl = [
                    float(r.train_loss_last_epoch)
                    for r in client_results
                    if r.train_loss_last_epoch is not None
                    and np.isfinite(float(r.train_loss_last_epoch))
                ]
                if vf:
                    _round_msg += f" mean_val_f1={float(np.mean(vf)):.4f}"
                if tl:
                    _round_msg += f" mean_train_loss={float(np.mean(tl)):.4f}"
            if pooled_test_counts is not None:
                _round_msg += (
                    f" pooled_tn={pooled_test_counts['tn']}"
                    f" pooled_tp={pooled_test_counts['tp']}"
                )
            if state_dependence_summary is not None:
                _round_msg += (
                    f" state_dep_single={state_dependence_summary['single_class_mean']}"
                    f" state_dep_mixed={state_dependence_summary['mixed_mean']}"
                )
            print(_round_msg, flush=True)
        except Exception:
            pass

        round_logs.append(
            {
                "round_idx": round_idx,
                "n_clients": len(selected_client_ids),
                "n_active_clients": len(active_client_ids),
                "n_bernoulli_active_clients": (
                    len(bernoulli_active)
                    if availability_profile == "iot_realistic"
                    else len(active_client_ids)
                ),
                "n_padded_to_min_active": (
                    max(0, len(active_client_ids) - len(bernoulli_active))
                    if availability_profile == "iot_realistic"
                    else 0
                ),
                "active_client_ids": list(active_client_ids),
                "inactive_client_ids": inactive_client_ids,
                "n_clients_trained": len(client_results),
                "cluster_strategy": cluster_strategy,
                "cluster_logs": cluster_logs,
                "pooled_test_counts": pooled_test_counts,
                "state_dependence": state_dependence_rows,
                "state_dependence_summary": state_dependence_summary,
                "client_metrics": [
                    {
                        "client_id": r.client_id,
                        "cluster": client_cluster_by_id.get(r.client_id, "global"),
                        "n_train_samples": r.n_train_samples,
                        "n_val_samples": r.n_val_samples,
                        "train_loss_last_epoch": r.train_loss_last_epoch,
                        "val_loss": r.val_loss,
                        "val_accuracy": r.val_accuracy,
                        "val_f1": r.val_f1,
                        "pos_weight_raw_value": r.pos_weight_raw_value,
                        "pos_weight_value": r.pos_weight_value,
                        "pos_weight_was_capped": r.pos_weight_was_capped,
                        **(round_drl_extras.get(r.client_id, {})),
                    }
                    for r in client_results
                ],
                "fog_logs": fog_logs,
            }
        )

    final_global_test_metrics = []
    drl_policy_baselines: Dict[str, Any] | None = None
    if global_state_dict is not None:
        with costs.phase("final_global_test_evaluation"):
            if local_model_kind in FED_SUPERVISED_LOCAL_MODELS:
                for cid in selected_client_ids:
                    if use_clustered_fl:
                        eval_state_dict = (
                            cluster_state_dicts.get(client_cluster_by_id[cid])
                            or global_state_dict
                        )
                    else:
                        eval_state_dict = global_state_dict
                    if personalize_head:
                        eval_state_dict = _merge_shared_with_personal_head(
                            eval_state_dict,
                            client_personal_state_dicts.get(cid) or fallback_personal_state_dict,
                            local_model_kind,
                        )
                    if eval_state_dict is None:
                        continue
                    metrics = evaluate_state_dict_on_test_bundle(
                        state_dict=eval_state_dict,
                        test_bundle=client_test_bundles[cid],
                        input_dim=len(global_feature_cols),
                        device=device,
                        local_model=local_model_kind,
                        seq_len=int(seq_len),
                        lstm_hidden_size=int(lstm_hidden_size),
                        lstm_num_layers=int(lstm_num_layers),
                    )
                    final_global_test_metrics.append(metrics)
            else:
                from federated.drl_gateway.evaluate import evaluate_sb3_fedavg_policy_on_clients

                assert drl_device_val is not None and drl_device_meta is not None
                personalize_ts = max(0, int(drl_personalize_finetune_timesteps))
                final_global_test_metrics = []
                if use_clustered_fl:
                    # Group clients by their cluster and call the SB3 evaluator
                    # once per cluster with the cluster-specific state dict.
                    for cluster in cluster_labels:
                        cluster_cids = [
                            cid
                            for cid in selected_client_ids
                            if client_cluster_by_id[cid] == cluster
                        ]
                        if not cluster_cids:
                            continue
                        eval_state_dict = (
                            cluster_state_dicts.get(cluster)
                            or global_state_dict
                        )
                        if eval_state_dict is None:
                            continue
                        cluster_metrics = evaluate_sb3_fedavg_policy_on_clients(
                            eval_state_dict,
                            device_data_val=drl_device_val,
                            device_meta=drl_device_meta,
                            feature_cols=list(global_feature_cols),
                            client_ids=list(cluster_cids),
                            slot_by_client=slot_by_client,
                            n_slots=n_fed_slots,
                            algo_name=sb3_algo_from_local_model(local_model_kind),
                            window_size=int(drl_window_size),
                            max_steps_episode=int(drl_max_steps_episode),
                            n_episodes=int(drl_eval_episodes),
                            device=device,
                            seed=int(seed),
                            reward_config=effective_drl_reward_config,
                            device_data_train=(
                                drl_device_train if personalize_ts > 0 else None
                            ),
                            local_finetune_timesteps=personalize_ts,
                        )
                        for row in cluster_metrics:
                            row["cluster"] = cluster
                        final_global_test_metrics.extend(cluster_metrics)
                else:
                    final_global_test_metrics = evaluate_sb3_fedavg_policy_on_clients(
                        global_state_dict,
                        device_data_val=drl_device_val,
                        device_meta=drl_device_meta,
                        feature_cols=list(global_feature_cols),
                        client_ids=list(selected_client_ids),
                        slot_by_client=slot_by_client,
                        n_slots=n_fed_slots,
                        algo_name=sb3_algo_from_local_model(local_model_kind),
                        window_size=int(drl_window_size),
                        max_steps_episode=int(drl_max_steps_episode),
                        n_episodes=int(drl_eval_episodes),
                        device=device,
                        seed=int(seed),
                        reward_config=effective_drl_reward_config,
                        device_data_train=drl_device_train if personalize_ts > 0 else None,
                        local_finetune_timesteps=personalize_ts,
                    )
                if drl_best_local_baseline and drl_last_local_policy_state_dicts:
                    baseline_candidates = []
                    best_candidate: Dict[str, Any] | None = None
                    for policy_cid, policy_state_dict in sorted(
                        drl_last_local_policy_state_dicts.items()
                    ):
                        # When clustering is on, an apples-to-apples baseline
                        # restricts each candidate to its own cluster's clients
                        # (the same scope the FedAvg policy is deployed on).
                        if use_clustered_fl:
                            cand_cluster = client_cluster_by_id[policy_cid]
                            candidate_client_ids = [
                                cid
                                for cid in selected_client_ids
                                if client_cluster_by_id[cid] == cand_cluster
                            ]
                        else:
                            cand_cluster = "global"
                            candidate_client_ids = list(selected_client_ids)
                        if not candidate_client_ids:
                            continue
                        candidate_metrics = evaluate_sb3_fedavg_policy_on_clients(
                            policy_state_dict,
                            device_data_val=drl_device_val,
                            device_meta=drl_device_meta,
                            feature_cols=list(global_feature_cols),
                            client_ids=list(candidate_client_ids),
                            slot_by_client=slot_by_client,
                            n_slots=n_fed_slots,
                            algo_name=sb3_algo_from_local_model(local_model_kind),
                            window_size=int(drl_window_size),
                            max_steps_episode=int(drl_max_steps_episode),
                            n_episodes=int(drl_eval_episodes),
                            device=device,
                            seed=int(seed) + _stable_seed_offset(policy_cid, 50_000),
                            reward_config=effective_drl_reward_config,
                            device_data_train=None,
                            local_finetune_timesteps=0,
                        )
                        candidate_summary = _summarize_per_client_test_metrics(
                            candidate_metrics
                        )
                        candidate = {
                            "policy_client_id": policy_cid,
                            "policy_client_profile": selected_client_profiles.get(
                                policy_cid,
                                {},
                            ).get("profile"),
                            "candidate_cluster": cand_cluster,
                            "n_candidate_client_ids": len(candidate_client_ids),
                            **candidate_summary,
                        }
                        baseline_candidates.append(candidate)
                        candidate_with_metrics = {
                            **candidate,
                            "per_client_metrics": candidate_metrics,
                        }
                        if best_candidate is None or float(
                            candidate["macro_test_f1"]
                        ) > float(best_candidate["macro_test_f1"]):
                            best_candidate = candidate_with_metrics
                    drl_policy_baselines = {
                        "best_last_local_policy": best_candidate,
                        "candidate_summaries": baseline_candidates,
                    }

    final_test_summary = _summarize_per_client_test_metrics(final_global_test_metrics)

    wall = costs.snapshot()["wall_time_seconds"]
    costs.record_note("total_wall_seconds_all_phases", round(total_wall_seconds(wall), 6))
    costs.record_note("n_selected_clients", len(selected_client_ids))
    costs.record_note("n_fogs", n_fogs)
    costs.record_note("rounds", rounds)
    costs.record_note("global_feature_dim", len(global_feature_cols))
    costs.record_note("availability_profile", availability_profile)
    costs.record_note("min_active_clients_effective", eff_min_active)

    mean_expected_participation: float | None = None
    if iot_client_metadata is not None:
        ps = [float(m["p_participate"]) for m in iot_client_metadata.values()]
        mean_expected_participation = float(sum(ps) / max(len(ps), 1))

    REPORTS_FL.mkdir(parents=True, exist_ok=True)
    drl_reward_config_used = effective_drl_reward_config
    extra_tag = _improvement_tag(
        local_model=local_model_kind,
        personalize_head=personalize_head,
        pos_weight_cap=pos_weight_cap,
        cluster_strategy=cluster_strategy,
        drl_reward_config=drl_reward_config_used,
        drl_personalize_finetune_timesteps=int(drl_personalize_finetune_timesteps),
        drl_augment_target_minority_frac=float(drl_augment_target_minority_frac),
        selection_mode=str(mode),
    )
    # The improvement tag does not encode the fog count or the kappa level.
    # Without these two suffixes, runs that differ only there (the fog
    # control's two-fog arm, each level of the kappa sweep) write one file and
    # the later run overwrites the earlier one. Single-fog, uncollapsed runs
    # keep their old names.
    if int(n_fogs) != 1:
        extra_tag += f"_nf{int(n_fogs)}"
    if collapse_ids:
        extra_tag += f"_kc{len(collapse_ids)}"
    from federated.runtime import report_run_tag

    extra_tag += report_run_tag()
    from federated.skew import cohort_kappa

    kappa_stats = cohort_kappa(selected_clients)
    summary = {
        "n_rows_dataset": len(df),
        "n_selected_clients": len(selected_client_ids),
        "selected_client_ids": selected_client_ids,
        "selected_client_profiles": selected_client_profiles,
        "kappa": kappa_stats["kappa"],
        "n_single_class_rows": kappa_stats["n_single_class"],
        "collapse_client_ids": collapse_ids,
        "n_fogs": n_fogs,
        "fog_assignment": {str(k): v for k, v in fog_map.items()},
        "rounds": rounds,
        "global_feature_dim": len(global_feature_cols),
        "round_logs": round_logs,
        "final_global_test_metrics": final_global_test_metrics,
        "final_global_test_summary": final_test_summary,
        "experiment_mode": mode,
        "aggregator": aggregator,
        "prox_mu": float(prox_mu),
        "seed": int(seed),
        "min_pos_threshold": min_pos,
        "min_neg_threshold": min_neg,
        "semi_min_pos_threshold": semi_min_pos,
        "semi_min_neg_threshold": semi_min_neg,
        "availability_profile": availability_profile,
        "min_active_clients": eff_min_active,
        "iot_client_metadata": iot_client_metadata,
        "mean_expected_participation_rate": mean_expected_participation,
        "mean_observed_participation_rate": (
            float(
                sum(r["n_active_clients"] for r in round_logs)
                / max(float(len(round_logs)) * len(selected_client_ids), 1.0)
            )
            if round_logs
            else None
        ),
        "local_model": local_model_kind,
        "drl_sb3_algo": (
            sb3_algo_from_local_model(local_model_kind)
            if local_model_kind in FED_DRL_LOCAL_MODELS
            else None
        ),
        "seq_len": int(seq_len),
        "lstm_hidden_size": int(lstm_hidden_size),
        "lstm_num_layers": int(lstm_num_layers),
        "seq_grad_clip": float(seq_grad_clip),
        "pos_weight_cap": (
            [float(pos_weight_cap[0]), float(pos_weight_cap[1])]
            if pos_weight_cap is not None
            else None
        ),
        "personalize_head": bool(personalize_head),
        "personalized_head_keys": ["fc.*"] if personalize_head else [],
        "cluster_strategy": cluster_strategy,
        "client_cluster_field": (
            "selected_client_profiles.profile"
            if use_clustered_fl
            else None
        ),
        "client_cluster_by_id": client_cluster_by_id if use_clustered_fl else None,
        "cluster_sample_weights": cluster_sample_weights if use_clustered_fl else None,
        "cluster_state_available": (
            sorted(cluster_state_dicts.keys())
            if use_clustered_fl
            else []
        ),
        "aggregation_scope": (
            "profile_cluster_shared_encoder_personal_head"
            if use_clustered_fl and personalize_head
            else "profile_cluster_full_state_dict"
            if use_clustered_fl
            else "shared_encoder_personal_head"
            if personalize_head
            else "full_state_dict"
        ),
        "drl_local_timesteps": int(drl_local_timesteps),
        "drl_window_size": int(drl_window_size),
        "drl_max_steps_episode": int(drl_max_steps_episode),
        "drl_eval_episodes": int(drl_eval_episodes),
        "drl_best_local_baseline": (
            bool(drl_best_local_baseline)
            if local_model_kind in FED_DRL_LOCAL_MODELS
            else None
        ),
        "drl_personalize_finetune_timesteps": (
            int(drl_personalize_finetune_timesteps)
            if local_model_kind in FED_DRL_LOCAL_MODELS
            else None
        ),
        "drl_augment_target_minority_frac": (
            float(drl_augment_target_minority_frac)
            if local_model_kind in FED_DRL_LOCAL_MODELS
            else None
        ),
        "drl_augment_max_rows": (
            int(drl_augment_max_rows)
            if local_model_kind in FED_DRL_LOCAL_MODELS
            else None
        ),
        "drl_augment_pool_scope": (
            str(drl_augment_pool_scope)
            if local_model_kind in FED_DRL_LOCAL_MODELS
            else None
        ),
        "selection_mode": str(mode),
        "one_class_to_mixed_ratio": (
            float(one_class_to_mixed_ratio)
            if str(mode).lower().strip() == "realistic_balanced"
            else None
        ),
        "drl_policy_baselines": drl_policy_baselines,
        "drl_reward_config": (
            asdict(drl_reward_config_used)
            if drl_reward_config_used is not None
            else None
        ),
        "costs": costs.snapshot(),
    }

    report_filename = (
        f"{_hfl_report_basename(mode, aggregator, prox_mu, availability_profile, seed, rounds, eff_min_active, local_model_kind, extra_tag)}.json"
    )
    out_path = REPORTS_FL / report_filename

    # Echo the final test summary to stdout BEFORE writing the JSON. If the
    # Kaggle kernel dies between this point and the json.dump (or the working
    # dir is wiped before download), the user still has the macro/weighted F1
    # values, plus the confusion totals, in the notebook log.
    try:
        ts = final_test_summary or {}
        _final_msg_lines = [
            "",
            "=" * 72,
            f"[hfl] FINAL test summary  mode={mode}  model={local_model_kind}  "
            f"agg={aggregator}{f' mu={prox_mu:g}' if aggregator == 'fedprox' else ''}  "
            f"seed={seed}  rounds={rounds}",
            "=" * 72,
        ]

        def _fmt(k: str) -> str:
            v = ts.get(k)
            try:
                return f"{float(v):.4f}" if v is not None else "—"
            except Exception:
                return str(v)

        _final_msg_lines.append(
            f"  macro    acc={_fmt('macro_test_accuracy')}  "
            f"prec={_fmt('macro_test_precision')}  rec={_fmt('macro_test_recall')}  "
            f"f1={_fmt('macro_test_f1')}  mcc={_fmt('macro_test_mcc')}"
        )
        _final_msg_lines.append(
            f"  weighted acc={_fmt('weighted_test_accuracy')}  "
            f"prec={_fmt('weighted_test_precision')}  rec={_fmt('weighted_test_recall')}  "
            f"f1={_fmt('weighted_test_f1')}"
        )
        if any(k in ts for k in ("micro_test_f1", "micro_test_accuracy")):
            _final_msg_lines.append(
                f"  micro    acc={_fmt('micro_test_accuracy')}  "
                f"prec={_fmt('micro_test_precision')}  rec={_fmt('micro_test_recall')}  "
                f"f1={_fmt('micro_test_f1')}"
            )
        if any(k in ts for k in ("total_tp", "total_tn", "total_fp", "total_fn")):
            _final_msg_lines.append(
                f"  conf     tp={int(ts.get('total_tp', 0))}  "
                f"tn={int(ts.get('total_tn', 0))}  "
                f"fp={int(ts.get('total_fp', 0))}  "
                f"fn={int(ts.get('total_fn', 0))}"
            )
        _final_msg_lines.append(f"  -> writing report: {out_path}")
        _final_msg_lines.append("=" * 72)
        print("\n".join(_final_msg_lines), flush=True)
    except Exception:
        pass

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {"summary": summary, "report_path": str(out_path)}
