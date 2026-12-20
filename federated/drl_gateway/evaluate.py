"""Offline evaluation of a trained SB3 gateway policy (classification + operational metrics)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from federated.drl_gateway.env import (
    GatewayRewardConfig,
    IoTEnv,
    accumulate_guard_step,
    build_gateway_pool,
    empty_guard_tally,
    guard_tally_report,
)
from federated.drl_gateway.fl_dqn_defaults import NET_ARCH, default_fl_reward_config


def _stable_seed_offset(value: str, modulo: int = 10_000) -> int:
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(modulo)


def classification_metrics_from_counts(counts: Dict[str, int]) -> Dict[str, float]:
    """Comprehensive set of binary-classification metrics derived purely from
    a (TP, TN, FP, FN) count quadruple.

    Every metric here propagates through the macro / weighted / micro
    aggregation pipeline used by ``_summarize_per_client_test_metrics`` (HFL
    orchestrator) and ``aggregate_per_client_metrics`` (baseline scripts),
    so adding a key here automatically extends every per-approach report.

    Naming conventions follow the IDS / medical-decision literature:

    - **accuracy** = (TP + TN) / N
    - **error_rate** = (FP + FN) / N = 1 - accuracy
    - **precision** = PPV = TP / (TP + FP)
    - **recall** = sensitivity = TPR = TP / (TP + FN)
    - **specificity** = TNR = TN / (TN + FP)
    - **npv** = TN / (TN + FN)
    - **fpr** = FP / (FP + TN)  (a.k.a. fall-out)
    - **fnr** = FN / (FN + TP)  (a.k.a. miss-rate)
    - **f1**, **f2** (recall-weighted), **f0_5** (precision-weighted) — F_beta
    - **balanced_accuracy** = (recall + specificity) / 2
    - **g_mean** = sqrt(recall * specificity) — imbalanced-classification headline
    - **fowlkes_mallows** = sqrt(precision * recall)
    - **threat_score** = TP / (TP + FP + FN) — Jaccard / Critical Success Index
    - **mcc** — Matthews correlation coefficient
    - **cohen_kappa** — agreement beyond chance
    - **informedness** = recall + specificity - 1 — Youden's J
    - **markedness** = precision + npv - 1
    - **prevalence** = (TP + FN) / N — true positive rate over the sample
    - **detection_rate** = TP / N
    - **false_alarm_rate** = FP / N
    - **detection_prevalence** = (TP + FP) / N — predicted positive rate
    - **diagnostic_odds_ratio** = (TP*TN) / (FP*FN) — DOR
    - **likelihood_ratio_pos** = TPR / FPR
    - **likelihood_ratio_neg** = FNR / TNR
    """
    tp, tn, fp, fn = counts["TP"], counts["TN"], counts["FP"], counts["FN"]
    n = tp + tn + fp + fn
    nan = float("nan")

    def _safe_div(num: float, den: float) -> float:
        return float(num) / float(den) if den else nan

    out: Dict[str, float] = {
        "n_decisions": float(n),
        "accuracy": _safe_div(tp + tn, n),
        "error_rate": _safe_div(fp + fn, n),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "npv": _safe_div(tn, tn + fn),
        "fpr": _safe_div(fp, fp + tn),
        "fnr": _safe_div(fn, tp + fn),
        "prevalence": _safe_div(tp + fn, n),
        "detection_rate": _safe_div(tp, n),
        "false_alarm_rate": _safe_div(fp, n),
        "detection_prevalence": _safe_div(tp + fp, n),
        "f1": nan,
        "f2": nan,
        "f0_5": nan,
        "balanced_accuracy": nan,
        "g_mean": nan,
        "fowlkes_mallows": nan,
        "threat_score": nan,
        "informedness": nan,
        "markedness": nan,
        "mcc": nan,
        "cohen_kappa": nan,
        "diagnostic_odds_ratio": nan,
        "likelihood_ratio_pos": nan,
        "likelihood_ratio_neg": nan,
    }

    p, r = out["precision"], out["recall"]
    sp, npv = out["specificity"], out["npv"]

    # F_beta family. F1 == harmonic mean of precision/recall; F2 weights
    # recall higher (security-relevant: missing an attack hurts more);
    # F0.5 weights precision higher (low-FP scenarios).
    def _f_beta(precision: float, recall: float, beta: float) -> float:
        if not (np.isfinite(precision) and np.isfinite(recall)):
            return nan
        b2 = beta * beta
        denom = b2 * precision + recall
        if denom <= 0:
            return nan
        return (1.0 + b2) * precision * recall / denom

    out["f1"] = _f_beta(p, r, 1.0)
    out["f2"] = _f_beta(p, r, 2.0)
    out["f0_5"] = _f_beta(p, r, 0.5)

    if np.isfinite(r) and np.isfinite(sp):
        out["balanced_accuracy"] = (r + sp) / 2.0
        # G-mean only well-defined when both are non-negative.
        out["g_mean"] = float(np.sqrt(max(r, 0.0) * max(sp, 0.0)))
        out["informedness"] = r + sp - 1.0

    if np.isfinite(p) and np.isfinite(r):
        out["fowlkes_mallows"] = float(np.sqrt(max(p, 0.0) * max(r, 0.0)))

    if np.isfinite(p) and np.isfinite(npv):
        out["markedness"] = p + npv - 1.0

    if (tp + fp + fn) > 0:
        out["threat_score"] = float(tp) / float(tp + fp + fn)

    denom_mcc = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_mcc > 0:
        out["mcc"] = ((tp * tn) - (fp * fn)) / float(np.sqrt(denom_mcc))

    # Cohen's kappa for binary labels:
    #   p_o = accuracy; p_e = ((TP+FP)(TP+FN) + (FN+TN)(FP+TN)) / N^2
    if n > 0:
        p_o = (tp + tn) / float(n)
        p_e = (
            (tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)
        ) / float(n * n)
        if (1.0 - p_e) > 0:
            out["cohen_kappa"] = (p_o - p_e) / (1.0 - p_e)

    if fp > 0 and fn > 0:
        out["diagnostic_odds_ratio"] = (tp * tn) / float(fp * fn)
    # else: leave NaN (perfect classification edge-cases blow this up)

    if np.isfinite(out["fpr"]) and out["fpr"] > 0 and np.isfinite(r):
        out["likelihood_ratio_pos"] = r / out["fpr"]
    if np.isfinite(sp) and sp > 0 and np.isfinite(out["fnr"]):
        out["likelihood_ratio_neg"] = out["fnr"] / sp

    return out


# Tuple of every metric key produced by ``classification_metrics_from_counts``
# (excluding ``n_decisions`` which is a sample count, not a metric to average).
# Used by the macro/weighted aggregators in ``_common.py`` and
# ``hfl_simulation.py`` so adding a metric above propagates everywhere.
COUNTS_METRIC_KEYS = (
    "accuracy",
    "error_rate",
    "precision",
    "recall",
    "specificity",
    "npv",
    "fpr",
    "fnr",
    "prevalence",
    "detection_rate",
    "false_alarm_rate",
    "detection_prevalence",
    "f1",
    "f2",
    "f0_5",
    "balanced_accuracy",
    "g_mean",
    "fowlkes_mallows",
    "threat_score",
    "informedness",
    "markedness",
    "mcc",
    "cohen_kappa",
    "diagnostic_odds_ratio",
    "likelihood_ratio_pos",
    "likelihood_ratio_neg",
)


def per_client_metrics_from_counts(
    *,
    client_id: str,
    counts: Dict[str, int],
    n_test_samples: int | None = None,
    extras: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a per-client metric row from a (TP/TN/FP/FN) count dict.

    Returns the same keys every baseline writer expects: ``client_id``,
    ``n_test_samples``, ``tp/tn/fp/fn``, plus ``test_<metric>`` for every
    entry in :data:`COUNTS_METRIC_KEYS`. NaN values are coerced to 0.0 so
    downstream JSON serialization and macro/weighted averaging stay clean
    (the convention matches ``sklearn``'s ``zero_division=0``).

    Pass ``extras`` to add DRL-specific fields (action counts, rewards) in
    one place.
    """
    tp = int(counts.get("TP", 0))
    tn = int(counts.get("TN", 0))
    fp = int(counts.get("FP", 0))
    fn = int(counts.get("FN", 0))
    n = int(n_test_samples if n_test_samples is not None else (tp + tn + fp + fn))
    metrics = classification_metrics_from_counts({"TP": tp, "TN": tn, "FP": fp, "FN": fn})
    row: Dict[str, Any] = {
        "client_id": client_id,
        "n_test_samples": max(n, 1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "test_pos_count": int(tp + fn),
        "pred_pos_count": int(tp + fp),
    }
    for key in COUNTS_METRIC_KEYS:
        v = metrics.get(key, float("nan"))
        try:
            v = float(v)
        except Exception:
            v = float("nan")
        row[f"test_{key}"] = float(v) if np.isfinite(v) else 0.0
    if extras:
        for k, v in extras.items():
            row[k] = v
    return row


def evaluate_trained_policy(
    *,
    model_zip_path: Path,
    algo_name: str,
    device_data_val: Dict[str, Any],
    client_ids: List[str],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    n_episodes: int = 20,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    seed: int = 0,
    deterministic: bool = True,
    reward_config: Optional[GatewayRewardConfig] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Load a Stable-Baselines3 checkpoint and roll out on the validation gateway pool.

    Aggregates TP/TN/FP/FN (from env step info), FPR, precision, recall, F1, and the
    mean number of Observe actions taken before each terminal Benign/Malicious decision.
    """
    try:
        from stable_baselines3 import A2C, DQN, PPO
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "evaluate_trained_policy requires stable-baselines3. "
            "Install: pip install stable-baselines3 gymnasium"
        ) from e

    path = Path(model_zip_path)
    if not path.is_file():
        return {"error": f"model file not found: {path}"}

    algo = str(algo_name).upper()
    cls = {"DQN": DQN, "PPO": PPO, "A2C": A2C}.get(algo)
    if cls is None:
        return {"error": f"unknown algo_name={algo_name!r}"}

    # Resolve device for loading the SB3 model
    if isinstance(device, str) and device.lower().strip() == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() and getattr(torch, "cuda", None) else "cpu"
        except Exception:
            device = "cpu"
    model = cls.load(str(path), device=str(device))

    _devices, val_gw = build_gateway_pool(
        device_data_val, list(client_ids), device_meta, weighted=False
    )
    rc = reward_config or GatewayRewardConfig()
    env = IoTEnv(
        val_gw,
        window_size=int(window_size),
        max_steps=int(max_steps_episode),
        feature_cols=list(feature_cols),
        reward_config=rc,
    )

    counts: Dict[str, int] = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    observe_before: List[int] = []
    ep_rewards: List[float] = []
    guard_tally = empty_guard_tally()

    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **kw):
            return x

    for ep in tqdm(range(int(n_episodes)), desc="eval episodes"):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=bool(deterministic))
            obs, _reward, terminated, _trunc, info = env.step(int(action))
            accumulate_guard_step(guard_tally, info)
            if info.get("guard_step") == "accepted_decision" and "classification" in info:
                tag = info["classification"]
                if tag in counts:
                    counts[tag] += 1
                if "n_observe_before_decision" in info:
                    observe_before.append(int(info["n_observe_before_decision"]))
            if terminated:
                if "episode_reward" in info:
                    ep_rewards.append(float(info["episode_reward"]))
            done = bool(terminated)

    metrics = classification_metrics_from_counts(counts)
    metrics["mean_observe_before_decision"] = float(np.mean(observe_before)) if observe_before else float("nan")
    metrics["std_observe_before_decision"] = float(np.std(observe_before)) if len(observe_before) > 1 else 0.0
    metrics["n_episodes"] = int(n_episodes)
    metrics["mean_episode_reward"] = float(np.mean(ep_rewards)) if ep_rewards else float("nan")
    metrics["guard_counts"] = guard_tally_report(guard_tally)
    return {
        "model_path": str(path),
        "algo": algo,
        "counts": counts,
        **metrics,
    }


def evaluate_dqn_fedavg_policy_on_clients(
    policy_state_dict: Dict[str, Any],
    *,
    device_data_val: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    client_ids: List[str],
    slot_by_client: Dict[str, int],
    n_slots: int,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    n_episodes: int = 5,
    device: str = "cpu",
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Backward-compatible alias for :func:`evaluate_sb3_fedavg_policy_on_clients` (DQN only)."""
    return evaluate_sb3_fedavg_policy_on_clients(
        policy_state_dict,
        device_data_val=device_data_val,
        device_meta=device_meta,
        feature_cols=feature_cols,
        client_ids=client_ids,
        slot_by_client=slot_by_client,
        n_slots=n_slots,
        algo_name="DQN",
        window_size=window_size,
        max_steps_episode=max_steps_episode,
        n_episodes=n_episodes,
        device=device,
        seed=seed,
    )


def _build_sb3_eval_model(
    algo_u: str,
    env,
    *,
    seed: int,
    device: str,
    enable_local_finetune: bool,
):
    """Construct an SB3 model that can either just predict, or briefly fine-tune.

    When ``enable_local_finetune`` is ``False`` we use the historical minimal
    eval config (tiny buffer, learning_starts past horizon for DQN) so that
    ``predict`` is the only meaningful operation. When ``True`` we use the
    Phase-4 continuing-round presets from
    :func:`federated.client.local_drl_fedavg.train_one_client_sb3_fedavg` so
    ``learn`` actually adapts the FedAvg init.
    """
    from stable_baselines3 import A2C, DQN, PPO

    cls_map = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
    Cls = cls_map[algo_u]
    policy_kwargs = {"net_arch": list(NET_ARCH)}

    if algo_u == "DQN":
        if enable_local_finetune:
            # Aggressive personalization preset: empirically, the soft-update
            # FedAvg-time settings (tau=0.005, lr=2e-4, gradient_steps=2)
            # did NOT move DQN macro-F1 in a ~3000-step fine-tune budget
            # because the target network barely shifts. For personalization
            # we want fast local adaptation, so use a higher LR, hard target
            # updates, and many gradient steps per env step.
            return DQN(
                "MlpPolicy",
                env,
                verbose=0,
                seed=int(seed),
                device=str(device),
                policy_kwargs=policy_kwargs,
                learning_rate=1e-3,
                buffer_size=20_000,
                learning_starts=100,
                batch_size=256,
                tau=1.0,
                target_update_interval=200,
                train_freq=1,
                gradient_steps=4,
                exploration_fraction=0.15,
                exploration_final_eps=0.02,
                max_grad_norm=10.0,
                gamma=0.99,
            )
        return DQN(
            "MlpPolicy",
            env,
            verbose=0,
            seed=int(seed),
            device=str(device),
            policy_kwargs=policy_kwargs,
            learning_rate=1e-4,
            buffer_size=1000,
            learning_starts=10_000,
        )
    if algo_u == "PPO":
        if enable_local_finetune:
            return PPO(
                "MlpPolicy",
                env,
                verbose=0,
                seed=int(seed),
                device=str(device),
                policy_kwargs=policy_kwargs,
                learning_rate=1e-4,
                n_steps=256,
                batch_size=256,
                n_epochs=10,
                gae_lambda=0.95,
                clip_range=0.2,
                clip_range_vf=0.2,
                ent_coef=0.005,
                vf_coef=0.5,
                target_kl=0.05,
                max_grad_norm=0.5,
                gamma=0.99,
            )
        return PPO(
            "MlpPolicy",
            env,
            verbose=0,
            seed=int(seed),
            device=str(device),
            policy_kwargs=policy_kwargs,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=1,
            ent_coef=0.0,
        )
    # A2C
    if enable_local_finetune:
        return A2C(
            "MlpPolicy",
            env,
            verbose=0,
            seed=int(seed),
            device=str(device),
            policy_kwargs=policy_kwargs,
            learning_rate=3e-4,
            n_steps=20,
            gae_lambda=0.95,
            ent_coef=0.005,
            vf_coef=0.5,
            max_grad_norm=0.5,
            gamma=0.99,
        )
    return A2C(
        "MlpPolicy",
        env,
        verbose=0,
        seed=int(seed),
        device=str(device),
        policy_kwargs=policy_kwargs,
        learning_rate=7e-4,
        n_steps=5,
        ent_coef=0.0,
    )


def evaluate_sb3_fedavg_policy_on_clients(
    policy_state_dict: Dict[str, Any],
    *,
    device_data_val: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    client_ids: List[str],
    slot_by_client: Dict[str, int],
    n_slots: int,
    algo_name: str = "DQN",
    window_size: int = 10,
    max_steps_episode: int = 2000,
    n_episodes: int = 5,
    device: str = "cpu",
    seed: int = 0,
    reward_config: Optional[GatewayRewardConfig] = None,
    device_data_train: Optional[Dict[str, Any]] = None,
    local_finetune_timesteps: int = 0,
) -> List[Dict[str, Any]]:
    """Roll out a **shared** SB3 policy (DQN / PPO / A2C) on each client's val gateway.

    Expects ``policy_state_dict`` from federated client training (``policy.state_dict()``).

    When ``local_finetune_timesteps > 0`` and ``device_data_train`` is provided,
    each client briefly fine-tunes the FedAvg policy on its own train split
    before evaluation (personalized FL+RL evaluation). This is the most effective
    single mitigation for non-IID gradient drift in policy-averaging FL because
    each device adapts the shared encoder to its own reward distribution without
    breaking the FedAvg contract upstream. ``device_data_train`` keys must align
    with ``client_ids``.
    """
    algo_u = str(algo_name).upper().strip()
    if algo_u not in {"DQN", "PPO", "A2C"}:
        raise ValueError(f"algo_name must be DQN, PPO, or A2C, got {algo_name!r}")

    finetune_ts = max(0, int(local_finetune_timesteps))
    if finetune_ts > 0 and device_data_train is None:
        raise ValueError(
            "local_finetune_timesteps > 0 requires device_data_train to be provided."
        )

    try:
        from stable_baselines3 import A2C, DQN, PPO  # noqa: F401 (used in helper)
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "evaluate_sb3_fedavg_policy_on_clients requires stable-baselines3."
        ) from e

    rc = reward_config or default_fl_reward_config()
    per_client: List[Dict[str, Any]] = []

    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **kw):
            return x

    for cid in tqdm(client_ids, desc="clients"):
        if cid not in device_data_val:
            raise KeyError(f"Missing val data for client {cid!r}")
        if finetune_ts > 0:
            assert device_data_train is not None
            if cid not in device_data_train:
                raise KeyError(
                    f"Missing train data for client {cid!r} (required for local fine-tune)."
                )
            _train_devices, train_gw = build_gateway_pool(
                device_data_train,
                [cid],
                device_meta,
                weighted=False,
            )
            finetune_env = IoTEnv(
                train_gw,
                window_size=int(window_size),
                max_steps=int(max_steps_episode),
                feature_cols=list(feature_cols),
                reward_config=rc,
                federated_device_oh_pad=int(n_slots),
                federated_client_slot=int(slot_by_client[cid]),
            )
            ft_seed = int(seed) + 7919 + _stable_seed_offset(cid)
            ft_model = _build_sb3_eval_model(
                algo_u,
                finetune_env,
                seed=ft_seed,
                device=device,
                enable_local_finetune=True,
            )
            ft_model.policy.load_state_dict(policy_state_dict, strict=True)
            if algo_u == "DQN":
                ft_model.q_net_target.load_state_dict(ft_model.q_net.state_dict())
            from federated.runtime import progress_bar_enabled

            ft_model.learn(total_timesteps=finetune_ts, progress_bar=progress_bar_enabled())
            personalized_state_dict = {
                k: v.detach().cpu().clone()
                for k, v in ft_model.policy.state_dict().items()
            }
        else:
            personalized_state_dict = policy_state_dict

        _devices, val_gw = build_gateway_pool(
            device_data_val,
            [cid],
            device_meta,
            weighted=False,
        )
        env = IoTEnv(
            val_gw,
            window_size=int(window_size),
            max_steps=int(max_steps_episode),
            feature_cols=list(feature_cols),
            reward_config=rc,
            federated_device_oh_pad=int(n_slots),
            federated_client_slot=int(slot_by_client[cid]),
        )
        model = _build_sb3_eval_model(
            algo_u,
            env,
            seed=int(seed),
            device=device,
            enable_local_finetune=False,
        )
        model.policy.load_state_dict(personalized_state_dict, strict=True)
        if algo_u == "DQN":
            model.q_net_target.load_state_dict(model.q_net.state_dict())

        counts: Dict[str, int] = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        action_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}
        observe_before: List[int] = []
        ep_rewards: List[float] = []
        guard_tally = empty_guard_tally()
        for ep in tqdm(range(int(n_episodes)), desc=f"ep/{cid}", leave=False):
            obs, _ = env.reset(seed=int(seed) + ep + _stable_seed_offset(cid))
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _r, terminated, _trunc, info = env.step(int(action))
                action_counts[int(info.get("action", int(action)))] = (
                    action_counts.get(int(info.get("action", int(action))), 0) + 1
                )
                accumulate_guard_step(guard_tally, info)
                if info.get("guard_step") == "accepted_decision" and "classification" in info:
                    tag = info["classification"]
                    if tag in counts:
                        counts[tag] += 1
                    if "n_observe_before_decision" in info:
                        observe_before.append(int(info["n_observe_before_decision"]))
                if terminated and "episode_reward" in info:
                    ep_rewards.append(float(info["episode_reward"]))
                done = bool(terminated)

        n_dec = int(sum(counts.values()))
        n_steps = sum(action_counts.values())
        extras: Dict[str, Any] = {
            "n_decisions": n_dec,
            "action_benign_count": int(action_counts.get(0, 0)),
            "action_malicious_count": int(action_counts.get(1, 0)),
            "action_observe_count": int(action_counts.get(2, 0)),
            "observe_action_rate": (
                float(action_counts.get(2, 0)) / float(n_steps) if n_steps else 0.0
            ),
            "mean_observe_before_decision": (
                float(np.mean(observe_before)) if observe_before else 0.0
            ),
            "mean_episode_reward": (
                float(np.mean(ep_rewards)) if ep_rewards else 0.0
            ),
            "personalized": bool(finetune_ts > 0),
            "personalize_finetune_timesteps": int(finetune_ts),
            **guard_tally_report(guard_tally),
        }
        per_client.append(
            per_client_metrics_from_counts(
                client_id=cid,
                counts=counts,
                n_test_samples=n_dec,
                extras=extras,
            )
        )
    return per_client
