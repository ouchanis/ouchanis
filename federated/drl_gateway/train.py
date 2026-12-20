"""Train SB3 DRL policies per fog on the IoT gateway env."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from dataclasses import asdict

from federated.drl_gateway.env import GatewayRewardConfig, IoTEnv, build_gateway_pool


def _make_monitored_env(
    gateway,
    feature_cols: List[str],
    window_size: int,
    max_steps: int,
    log_dir: Path,
    reward_config: GatewayRewardConfig | None = None,
):
    from stable_baselines3.common.monitor import Monitor

    env = IoTEnv(
        gateway,
        window_size=window_size,
        max_steps=max_steps,
        feature_cols=feature_cols,
        reward_config=reward_config,
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    return Monitor(env, filename=str(log_dir / "monitor.csv"))


class _DrlProgressJsonlCallback:
    """Logs env steps to JsonlEventLogger for live dashboards (Streamlit)."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Impl(BaseCallback):
            def __init__(self, emit, algo_name: str, fog_id: int, total_ts: int, interval: int):
                super().__init__(verbose=0)
                self._emit = emit
                self._algo = str(algo_name).upper()
                self._fog_id = int(fog_id)
                self._total = int(total_ts)
                self._interval = max(1, int(interval))
                self._last_logged = -1

            def _on_step(self) -> bool:
                ts = int(self.num_timesteps)
                if ts > 0 and ts != self._last_logged and ts % self._interval == 0:
                    self._last_logged = ts
                    self._emit(
                        "drl",
                        "train_progress",
                        algo=self._algo,
                        fog_id=self._fog_id,
                        timestep=ts,
                        total_timesteps_target=self._total,
                    )
                return True

        return _Impl(*args, **kwargs)


class _DrlEvalJsonlCallback:
    """EvalCallback that emits eval rows when validation reward updates."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import EvalCallback

        class _Impl(EvalCallback):
            def __init__(
                self,
                eval_env,
                emit,
                algo_name: str,
                fog_id: int,
                **eval_kwargs,
            ):
                super().__init__(eval_env, **eval_kwargs)
                self._emit = emit
                self._algo = str(algo_name).upper()
                self._fog_id = int(fog_id)
                self._prev_reward_snapshot: Any = object()

            def _on_step(self) -> bool:
                before = self.last_mean_reward
                out = super()._on_step()
                after = self.last_mean_reward
                if (
                    before != after
                    and after is not None
                    and isinstance(after, (int, float))
                    and math.isfinite(float(after))
                ):
                    self._emit(
                        "drl",
                        "train_eval",
                        algo=self._algo,
                        fog_id=self._fog_id,
                        timestep=int(self.num_timesteps),
                        eval_mean_reward=float(after),
                    )
                return out

        return _Impl(*args, **kwargs)


def train_sb3_for_fog_clients(
    *,
    algo_name: str,
    fog_id: int,
    client_ids: List[str],
    device_data_train: Dict[str, Any],
    device_data_val: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    total_timesteps: int,
    seed: int,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    eval_freq: int = 10_000,
    model_dir: Optional[Path] = None,
    event_log: Any = None,
    progress_log_interval: Optional[int] = None,
    reward_config: Optional[GatewayRewardConfig] = None,
    metrics_eval_episodes: Optional[int] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Train one SB3 algorithm on a uniform gateway over this fog's clients (train split).

    If ``event_log`` is set (e.g. :class:`federated.monitoring.jsonl_events.JsonlEventLogger`),
    emits ``train_progress`` and ``train_eval`` rows under level ``drl`` for live tracking.
    """
    try:
        from stable_baselines3 import A2C, DQN, PPO
        from stable_baselines3.common.callbacks import EvalCallback
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "DRL gateway training requires stable-baselines3. "
            "Install: pip install stable-baselines3 gymnasium"
        ) from e

    if len(client_ids) < 1:
        return {"algo": algo_name, "fog_id": fog_id, "skipped": True, "reason": "no clients"}

    algo_name = str(algo_name).upper()
    algo_cls = {"DQN": DQN, "PPO": PPO, "A2C": A2C}.get(algo_name)
    if algo_cls is None:
        raise ValueError(f"Unknown algo_name={algo_name!r}. Expected one of: DQN, PPO, A2C")

    train_devices, train_gw = build_gateway_pool(
        device_data_train, client_ids, device_meta, weighted=False
    )
    val_devices, val_gw = build_gateway_pool(
        device_data_val, client_ids, device_meta, weighted=False
    )

    tmp_root = Path(tempfile.mkdtemp(prefix=f"sb3_fog{fog_id}_"))
    rc = reward_config or GatewayRewardConfig()
    train_env = _make_monitored_env(
        train_gw,
        feature_cols,
        window_size,
        max_steps_episode,
        tmp_root / "train",
        reward_config=rc,
    )
    val_env = _make_monitored_env(
        val_gw,
        feature_cols,
        window_size,
        max_steps_episode,
        tmp_root / "val",
        reward_config=rc,
    )

    policy_kwargs = {"net_arch": [256, 256]}
    best_path = None
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
        best_path = str(model_dir / f"{algo_name.lower()}_fog{fog_id}")

    eval_kwargs = dict(
        best_model_save_path=best_path,
        eval_freq=max(eval_freq, 1),
        n_eval_episodes=5,
        deterministic=True,
        verbose=0,
    )

    base_kwargs: dict[str, Any] = dict(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=policy_kwargs,
        verbose=0,
        seed=seed + fog_id,
        gamma=0.99,
    )

    # Resolve device string: accept 'auto', 'cuda', 'cpu', 'cuda:0', etc.
    if isinstance(device, str) and device.lower().strip() == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() and getattr(torch, "cuda", None) else "cpu"
        except Exception:
            device = "cpu"
    # Pass device to SB3 so models / tensors use GPU when available
    base_kwargs["device"] = str(device)

    if algo_name == "DQN":
        base_kwargs.update(
            learning_rate=5e-4,
            buffer_size=min(100_000, max(10_000, total_timesteps * 2)),
            learning_starts=min(10_000, max(1000, total_timesteps // 10)),
            batch_size=128,
            exploration_fraction=0.5,
            exploration_final_eps=0.08,
            target_update_interval=1000,
        )
    elif algo_name == "PPO":
        base_kwargs.update(
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
        )
    else:  # A2C
        base_kwargs.update(
            learning_rate=7e-4,
            n_steps=5,
            gae_lambda=1.0,
            ent_coef=0.0,
        )

    if event_log is not None:
        emit = event_log.emit
        interval = progress_log_interval or max(2_000, int(total_timesteps) // 25)
        prog_cb = _DrlProgressJsonlCallback(
            emit, algo_name, fog_id, int(total_timesteps), interval
        )
        eval_cb = _DrlEvalJsonlCallback(
            val_env,
            emit,
            algo_name,
            fog_id,
            **eval_kwargs,
        )
        cbs = [prog_cb, eval_cb]
    else:
        eval_cb = EvalCallback(val_env, **eval_kwargs)
        cbs = [eval_cb]

    model = algo_cls(**base_kwargs)
    # SB3 progress bar, unless FL_DRL_PROGRESS_BAR=0 or tqdm/rich are missing.
    from federated.runtime import progress_bar_enabled

    model.learn(
        total_timesteps=int(total_timesteps),
        callback=cbs,
        progress_bar=progress_bar_enabled(),
    )

    mean_reward = float(eval_cb.last_mean_reward) if eval_cb.last_mean_reward is not None else float("nan")
    best_mean = float(eval_cb.best_mean_reward) if eval_cb.best_mean_reward is not None else float("nan")

    out: Dict[str, Any] = {
        "algo": algo_name,
        "fog_id": fog_id,
        "n_clients": len(client_ids),
        "client_ids": list(client_ids),
        "total_timesteps": int(total_timesteps),
        "eval_last_mean_reward": mean_reward,
        "eval_best_mean_reward": best_mean,
        "best_model_path": best_path,
        "feature_dim": len(feature_cols),
        "n_devices_in_pool": len(train_devices),
        "reward_config": asdict(rc),
    }

    if metrics_eval_episodes is not None and int(metrics_eval_episodes) > 0 and best_path is not None:
        from federated.drl_gateway.evaluate import evaluate_trained_policy

        zip_path = Path(best_path) / "best_model.zip"
        if zip_path.is_file():
            out["val_classification_metrics"] = evaluate_trained_policy(
                model_zip_path=zip_path,
                algo_name=algo_name,
                device_data_val=device_data_val,
                client_ids=list(client_ids),
                device_meta=device_meta,
                feature_cols=feature_cols,
                n_episodes=int(metrics_eval_episodes),
                window_size=int(window_size),
                max_steps_episode=int(max_steps_episode),
                seed=int(seed) + 1000 + fog_id,
                reward_config=rc,
            )

    return out
