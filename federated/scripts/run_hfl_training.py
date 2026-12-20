"""Run HFL supervised training under one or more modes.

Examples
--------
FedAvg, all three modes (default — same as before):

    python federated/scripts/run_hfl_training.py

FedAvg with **LSTM** clients (sliding windows, same FedAvg on ``state_dict``):

    python federated/scripts/run_hfl_training.py --local-model lstm --seq-len 10 --modes realistic

FedAvg with **GRU** clients (smaller param count than LSTM, same shape contract):

    python federated/scripts/run_hfl_training.py --local-model gru --seq-len 10 --modes realistic

Realistic sequence-client improvements (heterogeneity mitigation):

    python federated/scripts/run_hfl_training.py --local-model lstm --modes realistic \
        --personalized-head --seq-pos-weight-cap 0.25 4.0

    python federated/scripts/run_hfl_training.py --local-model gru --modes realistic \
        --cluster-strategy profile

Sequence trainers (``lstm`` / ``gru``) default to **5 federated rounds**
(matching the MLP path) and **no gradient clipping** (``--seq-grad-clip 0.0``)
— pinned by the Phase-4 calibration grid (see
``federated/scripts/run_phase4_seq_calibration.py`` and
``reports/phase4/sequence_calibration.md``). Empirically, the clipping knob
is a no-op on this architecture+data combo (gradient norms never reach
``1.0``), and going to 15 rounds costs LSTM ~0.126 macro F1 on realistic
non-IID. Class imbalance is handled exclusively by
``BCEWithLogitsLoss(pos_weight=...)`` in the local trainer.

**PPO** or **A2C** (Stable-Baselines3); FedAvg on **policy** weights; requires
``pip install stable-baselines3 gymnasium``:

    python federated/scripts/run_hfl_training.py --local-model drl_ppo --aggregator fedavg --modes realistic
    python federated/scripts/run_hfl_training.py --local-model drl_a2c --aggregator fedavg --modes realistic

Federated DRL reward override (missed malware costs more):

    python federated/scripts/run_hfl_training.py --local-model drl_dqn --modes realistic \
        --rounds 3 --drl-local-timesteps 50000 --drl-reward-fn 6 --drl-reward-fp 2

Random Forest and other models without a shared weight tensor are **not**
supported in this FL path (no FedAvg target).

FedProx (mu=0.01) on the realistic non-IID partition only:

    python federated/scripts/run_hfl_training.py \
        --aggregator fedprox --mu 0.01 --modes realistic

FedProx on all three modes with a stronger proximal pull:

    python federated/scripts/run_hfl_training.py \
        --aggregator fedprox --mu 0.1

Realistic non-IID with IoT-style partial client participation (Bernoulli per
round, FedAvg over actives only). If you omit ``--rounds``, this profile defaults
to **20** federated rounds (vs **5** for full participation) so sparse clients
still contribute enough updates on long GPU runs (e.g. Kaggle); override anytime.

    python federated/scripts/run_hfl_training.py \
        --modes realistic --availability-profile iot_realistic --seed 42

Reports land in ``federated/reports/`` with filenames that encode the
aggregator so FedAvg runs and FedProx runs do not overwrite each other.
"""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from federated.orchestration.hfl_simulation import run_training_loop
from federated.drl_gateway.env import GatewayRewardConfig
from federated.drl_gateway.fl_dqn_defaults import default_fl_reward_config
from federated.orchestration.iot_profiles import (
    IOT_DEFAULT_MIN_ACTIVE_CLIENTS,
    IOT_REALISTIC_DEFAULT_ROUNDS,
)

# Full-participation default when ``--rounds`` is omitted (``none`` profile).
FULL_PARTICIPATION_DEFAULT_ROUNDS = 5

# Sequence-trainer default when ``--rounds`` is omitted. Phase-4 calibration
# (``federated/scripts/run_phase4_seq_calibration.py``) showed that going from
# 5 to 15 rounds COSTS LSTM ~0.126 macro F1 on realistic per-IP partitions
# (0.7002 -> 0.5741) — the textbook FedAvg client-drift pathology under
# non-IID data — and is roughly flat for GRU on macro (with a moderate
# weighted-F1 gain). To keep a single comparable thesis config across both
# architectures, the default matches the MLP path. Override with
# ``--rounds N`` when an architecture-specific sweep is needed.
SEQUENCE_DEFAULT_ROUNDS = 5
SEQUENCE_LOCAL_MODELS = frozenset({"lstm", "gru"})


def print_summary(label: str, result: dict) -> None:
    summary = result["summary"]

    print(f"\n{'=' * 70}")
    print(label)
    print(f"{'=' * 70}")
    print("Report:    ", result["report_path"])
    print("Mode:      ", summary["experiment_mode"])
    print(
        "Aggregator:",
        summary.get("aggregator", "fedavg"),
        f"(mu={summary.get('prox_mu', 0.0)})",
    )
    print("Availability:", summary.get("availability_profile", "none"))
    print("Min active / round:", summary.get("min_active_clients", "—"))
    print("Local model:   ", summary.get("local_model", "mlp"))
    if summary.get("drl_sb3_algo"):
        print("SB3 algo:      ", summary["drl_sb3_algo"])
    print("Selected clients:", summary["n_selected_clients"])
    print("Rounds:    ", summary["rounds"])
    print("Feature dim:", summary["global_feature_dim"])
    if summary.get("personalize_head"):
        print("Personalized:", summary.get("aggregation_scope"))
    if summary.get("pos_weight_cap"):
        print("pos_weight cap:", summary.get("pos_weight_cap"))
    if summary.get("cluster_strategy") and summary.get("cluster_strategy") != "none":
        print("Clustered FL:", summary.get("cluster_strategy"))
    if summary.get("drl_reward_config"):
        print("DRL reward: ", summary.get("drl_reward_config"))
    if summary.get("drl_personalize_finetune_timesteps"):
        print(
            "DRL personalize fine-tune timesteps:",
            summary.get("drl_personalize_finetune_timesteps"),
        )
    baseline = summary.get("drl_policy_baselines") or {}
    best_local = baseline.get("best_last_local_policy")
    if best_local:
        print(
            "Best local DRL policy macro F1:",
            f"{float(best_local.get('macro_test_f1', 0.0)):.4f}",
        )

    test_summary = summary["final_global_test_summary"]
    print("\nFinal global test summary")
    print(f"  Macro accuracy:    {test_summary['macro_test_accuracy']:.4f}")
    if "macro_test_precision" in test_summary:
        print(f"  Macro precision:   {test_summary['macro_test_precision']:.4f}")
    if "macro_test_recall" in test_summary:
        print(f"  Macro recall:      {test_summary['macro_test_recall']:.4f}")
    print(f"  Macro F1:          {test_summary['macro_test_f1']:.4f}")
    if "macro_test_specificity" in test_summary:
        print(f"  Macro specificity: {test_summary['macro_test_specificity']:.4f}")
    if "macro_test_fpr" in test_summary:
        print(f"  Macro FPR:         {test_summary['macro_test_fpr']:.4f}")
    if "macro_test_fnr" in test_summary:
        print(f"  Macro FNR:         {test_summary['macro_test_fnr']:.4f}")
    if "macro_test_balanced_accuracy" in test_summary:
        print(f"  Macro bal. acc:    {test_summary['macro_test_balanced_accuracy']:.4f}")
    if "macro_test_mcc" in test_summary:
        print(f"  Macro MCC:         {test_summary['macro_test_mcc']:.4f}")
    print(f"  Weighted accuracy: {test_summary['weighted_test_accuracy']:.4f}")
    print(f"  Weighted F1:       {test_summary['weighted_test_f1']:.4f}")
    if "micro_test_f1" in test_summary:
        print(f"  Micro F1:          {test_summary['micro_test_f1']:.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hierarchical FL supervised training (FedAvg or FedProx).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--aggregator",
        choices=["fedavg", "fedprox"],
        default="fedavg",
        help="Federated strategy. FedProx adds a client-side proximal term.",
    )
    p.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="FedProx proximal weight mu. Required (and >0) when --aggregator=fedprox. "
             "Typical range: 1e-3 to 1.0.",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=["controlled", "semi_controlled", "realistic"],
        choices=["controlled", "semi_controlled", "realistic"],
        help="One or more partition modes to run.",
    )
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument(
        "--rounds",
        type=int,
        default=None,
        metavar="N",
        help="Federated rounds. Omitted => "
        f"{FULL_PARTICIPATION_DEFAULT_ROUNDS} for MLP, "
        f"{SEQUENCE_DEFAULT_ROUNDS} for sequence trainers (lstm/gru), "
        f"{IOT_REALISTIC_DEFAULT_ROUNDS} for --availability-profile=iot_realistic; "
        "override with --rounds N.",
    )
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--device",
        default="auto",
        help="Torch device: 'auto' (cuda if available else cpu), 'cuda', 'cuda:0', 'cpu'.",
    )
    p.add_argument("--min-pos", type=int, default=50)
    p.add_argument("--min-neg", type=int, default=50)
    p.add_argument("--semi-min-pos", type=int, default=10)
    p.add_argument("--semi-min-neg", type=int, default=10)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global RNG seed (Python, NumPy, PyTorch, CUDA, cuDNN). "
             "Re-runs with the same --seed and config are bit-reproducible.",
    )
    p.add_argument(
        "--availability-profile",
        choices=["none", "iot_realistic"],
        default="none",
        help="Partial client participation: 'iot_realistic' samples active clients "
        "per round from IoT-style availability (FedAvg with partial participation).",
    )
    p.add_argument(
        "--min-active-clients",
        type=int,
        default=None,
        metavar="K",
        help="IoT profile only: minimum devices that train each round after Bernoulli "
        "sampling (extras picked at random from inactives). Omitted => 3 for "
        "iot_realistic, 1 for none. Use 1 to disable the floor (pure Bernoulli).",
    )
    p.add_argument(
        "--local-model",
        choices=["mlp", "lstm", "gru", "drl_dqn", "drl_ppo", "drl_a2c"],
        default="mlp",
        help="Federated client model. MLP/LSTM/GRU: supervised BCE. Sequence "
        "trainers (LSTM/GRU) inherit the 5-round MLP default; pass "
        "--rounds N to sweep. drl_*: SB3 DQN/PPO/A2C on the gateway env; "
        "FedAvg on policy weights. Random Forest is not supported.",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=10,
        metavar="T",
        help="LSTM sliding-window length (also used for LSTM final eval).",
    )
    p.add_argument("--lstm-hidden-size", type=int, default=64)
    p.add_argument("--lstm-num-layers", type=int, default=1)
    p.add_argument(
        "--seq-grad-clip",
        type=float,
        default=0.0,
        metavar="C",
        help="Max-norm for gradient clipping on the sequence local trainer "
        "(LSTM/GRU). 0.0 (default) disables clipping; the Phase-4 "
        "calibration grid showed clipping at 1.0 and 5.0 to be no-ops on "
        "this data (gradient norms never reach the cap), so the knob is "
        "kept for completeness but not enabled by default. Ignored for MLP.",
    )
    p.add_argument(
        "--seq-pos-weight-cap",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN", "MAX"),
        help="Optional clamp for per-client BCE pos_weight=neg/pos. Useful for "
        "realistic per-IP LSTM/GRU runs where one-class devices produce extreme "
        "local objectives. Example: --seq-pos-weight-cap 0.25 4.0.",
    )
    p.add_argument(
        "--personalized-head",
        action="store_true",
        help="LSTM/GRU only: FedAvg the recurrent encoder while keeping each "
        "client's fc.* classifier head private. Evaluates each client with the "
        "shared encoder plus its own head.",
    )
    p.add_argument(
        "--cluster-strategy",
        choices=["none", "profile"],
        default="none",
        help="With 'profile', train/aggregate separate global models for "
        "mixed, malicious-only, and benign-only clients. Supported for both "
        "supervised (LSTM/GRU/MLP) and federated DRL (DQN/PPO/A2C). On the "
        "realistic per-IP partition this is the main lever for breaking the "
        "macro-F1 ceiling imposed by averaging policies across heterogeneous "
        "client class distributions.",
    )
    p.add_argument(
        "--drl-local-timesteps",
        type=int,
        default=12_000,
        help="SB3 env steps per client per FL round (``--local-model drl_*``).",
    )
    p.add_argument("--drl-window-size", type=int, default=10)
    p.add_argument("--drl-max-steps-episode", type=int, default=2000)
    p.add_argument(
        "--drl-eval-episodes",
        type=int,
        default=12,
        help="Val rollouts per client after training (``--local-model drl_*``).",
    )
    p.add_argument("--drl-reward-correct", type=float, default=None)
    p.add_argument("--drl-reward-fp", type=float, default=None)
    p.add_argument("--drl-reward-fn", type=float, default=None)
    p.add_argument("--drl-reward-observe", type=float, default=None)
    p.add_argument(
        "--skip-drl-best-local-baseline",
        action="store_true",
        help="Skip evaluating the final round's best last local policy baseline.",
    )
    p.add_argument(
        "--drl-personalize-finetune-timesteps",
        type=int,
        default=0,
        metavar="T",
        help="DRL only: per-client SB3 fine-tune budget run after FedAvg, "
        "before evaluation. Each client briefly refines the averaged policy "
        "on its own train split (personalized FL+RL eval). Recommended: "
        "2000-5000 for the realistic per-IP partition. 0 disables.",
    )
    args = p.parse_args()
    if args.rounds is None:
        if args.availability_profile == "iot_realistic":
            args.rounds = IOT_REALISTIC_DEFAULT_ROUNDS
        elif str(args.local_model).lower() in SEQUENCE_LOCAL_MODELS:
            args.rounds = SEQUENCE_DEFAULT_ROUNDS
        else:
            args.rounds = FULL_PARTICIPATION_DEFAULT_ROUNDS
    if args.min_active_clients is not None and args.min_active_clients < 1:
        raise SystemExit("ERROR: --min-active-clients must be >= 1.")
    if args.seq_pos_weight_cap is not None:
        lo, hi = args.seq_pos_weight_cap
        if lo <= 0.0 or hi <= 0.0 or lo > hi:
            raise SystemExit("ERROR: --seq-pos-weight-cap requires 0 < MIN <= MAX.")
        if str(args.local_model).lower() not in SEQUENCE_LOCAL_MODELS:
            raise SystemExit("ERROR: --seq-pos-weight-cap is only supported for --local-model lstm|gru.")
    if args.personalized_head and str(args.local_model).lower() not in SEQUENCE_LOCAL_MODELS:
        raise SystemExit("ERROR: --personalized-head is only supported for --local-model lstm|gru.")
    # Profile clustering is now supported for federated DRL as well — each
    # behavior profile keeps its own averaged policy, which removes the
    # macro-F1 cap caused by averaging policies across benign-only,
    # malicious-only and mixed clients into a single global model.
    if (
        int(args.drl_personalize_finetune_timesteps) > 0
        and not str(args.local_model).lower().startswith("drl_")
    ):
        raise SystemExit(
            "ERROR: --drl-personalize-finetune-timesteps > 0 requires --local-model drl_*."
        )
    return args


def resolve_device(requested: str) -> str:
    """Resolve a user-facing device string to a concrete torch device.

    "auto" picks "cuda" if a CUDA build of torch is available and a GPU is
    visible, else falls back to "cpu". Explicit values ("cuda", "cuda:0",
    "cpu") are validated against availability and downgraded with a warning
    rather than raising — this is friendlier for shared notebooks (Kaggle,
    Colab) where a kernel may be re-run on a CPU instance.
    """
    requested = (requested or "auto").lower().strip()

    try:
        import torch
    except Exception:
        print(f"[device] torch not importable; falling back to cpu.", flush=True)
        return "cpu"

    cuda_available = bool(getattr(torch, "cuda", None)) and torch.cuda.is_available()

    if requested == "auto":
        chosen = "cuda" if cuda_available else "cpu"
    elif requested.startswith("cuda"):
        if not cuda_available:
            print(
                f"[device] {requested!r} requested but CUDA is unavailable; "
                "falling back to cpu.",
                flush=True,
            )
            chosen = "cpu"
        else:
            chosen = requested
    else:
        chosen = requested

    if chosen.startswith("cuda") and cuda_available:
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown GPU"
        print(f"[device] using {chosen} ({name})", flush=True)
    else:
        print(f"[device] using {chosen}", flush=True)
    return chosen


def main() -> None:
    args = parse_args()

    if args.aggregator == "fedprox" and args.mu <= 0.0:
        raise SystemExit(
            "ERROR: --aggregator=fedprox requires --mu > 0 "
            "(typical: 0.01). Use --mu 0.01 to start."
        )
    if args.aggregator == "fedprox" and str(args.local_model).lower().startswith("drl_"):
        raise SystemExit(
            "ERROR: FedProx is not supported with federated DRL (--local-model drl_*); use FedAvg."
        )

    resolved_device = resolve_device(args.device)

    drl_reward_overrides = {
        "correct_reward": args.drl_reward_correct,
        "false_positive_penalty": args.drl_reward_fp,
        "false_negative_penalty": args.drl_reward_fn,
        "observe_cost": args.drl_reward_observe,
    }
    drl_reward_config = None
    if any(v is not None for v in drl_reward_overrides.values()):
        if not str(args.local_model).lower().startswith("drl_"):
            raise SystemExit("ERROR: --drl-reward-* options require --local-model drl_*.")
        base = default_fl_reward_config()
        vals = {
            "correct_reward": base.correct_reward,
            "false_positive_penalty": base.false_positive_penalty,
            "false_negative_penalty": base.false_negative_penalty,
            "observe_cost": base.observe_cost,
        }
        for key, value in drl_reward_overrides.items():
            if value is not None:
                if float(value) <= 0.0:
                    raise SystemExit(f"ERROR: --drl-reward-* values must be positive; got {value}.")
                vals[key] = float(value)
        drl_reward_config = GatewayRewardConfig(**vals)

    if args.availability_profile == "iot_realistic":
        _mk = args.min_active_clients if args.min_active_clients is not None else IOT_DEFAULT_MIN_ACTIVE_CLIENTS
        print(
            f"[hfl] iot_realistic: {args.rounds} rounds, min_active_clients={_mk} "
            f"(override with --rounds / --min-active-clients; use --min-active-clients 1 for pure Bernoulli)",
            flush=True,
        )

    if args.local_model != "mlp":
        print(f"[hfl] local_model={args.local_model}", flush=True)
    if args.personalized_head:
        print("[hfl] personalized sequence head enabled (aggregate encoder only)", flush=True)
    if args.cluster_strategy != "none":
        print(f"[hfl] clustered FL strategy={args.cluster_strategy}", flush=True)
    if args.seq_pos_weight_cap is not None:
        print(f"[hfl] pos_weight cap={args.seq_pos_weight_cap}", flush=True)
    if drl_reward_config is not None:
        print(f"[hfl] DRL reward override={drl_reward_config}", flush=True)

    common_kwargs = dict(
        min_flows=args.min_flows,
        n_fogs=args.n_fogs,
        max_clients=args.max_clients,
        local_epochs=args.local_epochs,
        rounds=args.rounds,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        device=resolved_device,
        min_pos=args.min_pos,
        min_neg=args.min_neg,
        semi_min_pos=args.semi_min_pos,
        semi_min_neg=args.semi_min_neg,
        aggregator=args.aggregator,
        prox_mu=args.mu,
        seed=args.seed,
        availability_profile=args.availability_profile,
        min_active_clients=args.min_active_clients,
        local_model=args.local_model,
        seq_len=args.seq_len,
        lstm_hidden_size=args.lstm_hidden_size,
        lstm_num_layers=args.lstm_num_layers,
        seq_grad_clip=args.seq_grad_clip,
        pos_weight_cap=(
            tuple(float(x) for x in args.seq_pos_weight_cap)
            if args.seq_pos_weight_cap is not None
            else None
        ),
        personalize_head=args.personalized_head,
        cluster_strategy=args.cluster_strategy,
        drl_local_timesteps=args.drl_local_timesteps,
        drl_window_size=args.drl_window_size,
        drl_max_steps_episode=args.drl_max_steps_episode,
        drl_eval_episodes=args.drl_eval_episodes,
        drl_reward_config=drl_reward_config,
        drl_best_local_baseline=not args.skip_drl_best_local_baseline,
        drl_personalize_finetune_timesteps=int(args.drl_personalize_finetune_timesteps),
    )

    label_prefix = args.aggregator.upper()
    if args.aggregator == "fedprox":
        label_prefix = f"FEDPROX (mu={args.mu})"

    for mode in args.modes:
        result = run_training_loop(mode=mode, **common_kwargs)
        print_summary(f"{label_prefix} — {mode.upper()} HFL", result)


if __name__ == "__main__":
    main()
