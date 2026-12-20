"""Split a campaign into independent jobs: one experiment cell and one seed each.

Every job calls an existing entry point under ``federated/scripts`` with a
tag that no other job uses. All files a job writes carry that tag, so the
runner can find them afterwards even when several jobs run at once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from vm.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]

# Evaluation steps only run the policy forward, so they cost less than a
# training step. The factor only orders jobs and estimates time.
EVAL_FACTOR = 0.6

# run_all approach keys -> short job-id stems. The order is run_all's order.
RUN_ALL_SHORT: Dict[str, str] = {
    "centralized_rf": "rf",
    "standard_hfl": "mlp",
    "centralized_drl": "cdqn",
    "local_only_drl": "local",
    "fedavg_drl": "pa",
    "hfl_drl": "hfldrl",
}

KAPPA_ARMS: Dict[str, str] = {
    "plain_fedavg": "plain",
    "cluster_and_within_fog_augmentation": "m23",
}

# Supervised federated configurations behind Tables 10 and 11.
SUPERVISED: List[Dict[str, Any]] = [
    {"key": "mlp-ctrl", "mode": "controlled", "model": "mlp", "extra": []},
    {"key": "mlp-semi", "mode": "semi_controlled", "model": "mlp", "extra": []},
    {"key": "mlp-real", "mode": "realistic", "model": "mlp", "extra": []},
    {"key": "lstm", "mode": "realistic", "model": "lstm", "extra": ["--seq-len", "10"]},
    {"key": "gru", "mode": "realistic", "model": "gru", "extra": ["--seq-len", "10"]},
    {
        "key": "gru-imp",
        "mode": "realistic",
        "model": "gru",
        "extra": [
            "--seq-len", "10",
            "--personalized-head",
            "--seq-pos-weight-cap", "0.25", "4.0",
            "--cluster-strategy", "profile",
        ],
    },
]


@dataclass
class Job:
    id: str
    group: str
    seed: int
    tag: str
    argv: List[str]
    cost: float
    mem_gb: float
    outputs: List[str]
    primary: List[str]
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Job":
        return Job(**raw)


def mu_tag(mu: float) -> str:
    return f"{float(mu):g}".replace(".", "p").replace("-", "m").replace("+", "")


def seed_tag(seed: int) -> str:
    return f"s{int(seed):02d}"


def campaign_rel(campaign_dir: Path) -> str:
    try:
        return campaign_dir.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return campaign_dir.resolve().as_posix()


def fed_cost(rounds: int, n_clients: int, settings: Settings, *, per_round_eval: bool) -> float:
    train = rounds * n_clients * settings.local_steps
    n_evals = rounds if per_round_eval else 1
    evals = n_evals * n_clients * settings.eval_episodes * settings.max_steps_episode * EVAL_FACTOR
    return float(train + evals)


# ---------------------------------------------------------------- cohorts


def _plan_file(cmd: List[str], produced: Path, keep_as: Path) -> Dict[str, Any]:
    """Run a sweep script without ``--execute`` and keep its schedule file."""
    if not keep_as.is_file():
        proc = subprocess.run(
            [sys.executable, *cmd],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=_plain_env(),
        )
        if proc.returncode != 0 or not produced.is_file():
            raise SystemExit(
                f"Could not plan with {' '.join(cmd)}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
        keep_as.parent.mkdir(parents=True, exist_ok=True)
        produced.replace(keep_as)
    return json.loads(keep_as.read_text(encoding="utf-8"))


def _plain_env() -> Dict[str, str]:
    import os

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def resolve_cohorts(settings: Settings, campaign_dir: Path) -> Dict[str, Any]:
    """Client ids of the R8 pool, the kappa levels, and the RB5 cohort.

    Computed by the sweep scripts themselves (plan mode, no training) and
    kept in the campaign folder, so the job list is built from the same
    selection code the jobs will run.
    """
    plan_dir = campaign_dir / "plan"
    tag = f"{settings.campaign}-plan"
    kappa = _plan_file(
        ["federated/scripts/baselines/run_kappa_sweep.py", "--tag", tag],
        REPO_ROOT / "reports" / "baselines" / f"revision_kappa_schedule_{tag}.json",
        plan_dir / "kappa_schedule.json",
    )
    fog = _plan_file(
        ["federated/scripts/baselines/run_fog_controls.py", "--tag", tag],
        REPO_ROOT / "reports" / "baselines" / f"revision_fog_controls_{tag}.json",
        plan_dir / "fog_plan.json",
    )
    return {
        "r8_client_ids": list(kappa["pool"]["client_ids"]),
        "kappa_levels": [
            {
                "index": i,
                "kappa": float(level["kappa"]),
                "n_collapsed": int(level["n_collapsed"]),
                "collapsed_client_ids": list(level["collapsed_client_ids"]),
                "profiles": dict(level.get("profiles") or {}),
            }
            for i, level in enumerate(kappa["levels"])
        ],
        "rb5_client_ids": list(fog["client_ids"]),
        "rb5_fogs": [
            {"fog_id": int(f["fog_id"]), "client_ids": list(f["client_ids"])}
            for f in fog["fogs"]
        ],
    }


# ---------------------------------------------------------------- planning


def build_jobs(settings: Settings, campaign_dir: Path, cohorts: Dict[str, Any]) -> List[Job]:
    jobs: List[Job] = []
    raw_rel = campaign_rel(campaign_dir / "raw")
    k_r8 = len(cohorts["r8_client_ids"])
    k_rb5 = len(cohorts["rb5_client_ids"])
    n_fogs_rb5 = len(cohorts["rb5_fogs"])
    common_eval = [
        "--drl-eval-episodes", str(settings.eval_episodes),
        "--drl-max-steps-episode", str(settings.max_steps_episode),
    ]

    def tag_for(job_id: str) -> str:
        return f"{settings.campaign}-{job_id}"

    for seed in settings.seeds:
        st = seed_tag(seed)

        if "central_nb" in settings.groups:
            for algo in ("DQN", "PPO", "A2C"):
                job_id = f"cnb-{algo.lower()}-{st}"
                tag = tag_for(job_id)
                argv = [
                    "federated/scripts/run_centralized_drl_notebook.py",
                    "--seeds", str(seed),
                    "--algos", algo,
                    "--timesteps", str(settings.central_steps),
                    "--eval-steps", str(settings.nb_eval_steps),
                    "--window", str(settings.window),
                    "--max-steps-episode", str(settings.max_steps_episode),
                    "--device", settings.device,
                    "--tag", tag,
                    "--out-dir", f"{raw_rel}/central_nb",
                    "--model-dir", f"{raw_rel}/models",
                ]
                if settings.profile == "revision":
                    argv.append("--revision-protocol")
                jobs.append(
                    Job(
                        id=job_id,
                        group="central_nb",
                        seed=int(seed),
                        tag=tag,
                        argv=argv,
                        cost=float(settings.central_steps + settings.nb_eval_steps * EVAL_FACTOR),
                        mem_gb=2.0,
                        outputs=[
                            f"{raw_rel}/central_nb/drl_test_metrics_notebook_{tag}_*",
                            f"{raw_rel}/models/notebook_{tag}_*",
                        ],
                        primary=[f"{raw_rel}/central_nb/drl_test_metrics_notebook_{tag}_*.json"],
                        meta={"algo": algo},
                    )
                )

        if "run_all" in settings.groups:
            from federated.scripts.baselines import run_all as ra

            for key, short in RUN_ALL_SHORT.items():
                job_id = f"ra-{short}-{st}"
                tag = tag_for(job_id)
                ns = argparse.Namespace(
                    mode="realistic_balanced",
                    max_clients=8,
                    min_flows=300,
                    seed=int(seed),
                    one_class_to_mixed_ratio=1.5,
                    tag=tag,
                    rf_n_estimators=int(settings.rf_estimators),
                    centralized_drl_timesteps=int(settings.central_steps),
                    device=settings.device,
                    drl_timesteps=int(settings.local_steps),
                    drl_rounds=int(settings.rounds),
                    hfl_rounds=int(settings.rounds),
                    revision_protocol=True,
                )
                argv = [ra.APPROACH_REGISTRY[key]["script"]]
                argv += ra._common_cohort_args(ns) + ra._per_approach_args(key, ns)
                if key in ("centralized_drl", "local_only_drl"):
                    argv += [
                        "--eval-episodes", str(settings.eval_episodes),
                        "--max-steps-episode", str(settings.max_steps_episode),
                    ]
                    cost = (
                        settings.central_steps
                        if key == "centralized_drl"
                        else k_rb5 * settings.local_steps
                    ) + k_rb5 * settings.eval_episodes * settings.max_steps_episode * EVAL_FACTOR
                elif key in ("fedavg_drl", "hfl_drl"):
                    argv += common_eval
                    cost = fed_cost(settings.rounds, k_rb5, settings, per_round_eval=(key == "fedavg_drl"))
                    if key == "hfl_drl":
                        argv += ["--drl-personalize-finetune-timesteps", str(settings.finetune_steps)]
                        cost += k_rb5 * settings.finetune_steps
                elif key == "standard_hfl":
                    cost = 2_000.0 * settings.rounds
                else:  # centralized_rf
                    cost = 20_000.0
                jobs.append(
                    Job(
                        id=job_id,
                        group="run_all",
                        seed=int(seed),
                        tag=tag,
                        argv=argv,
                        cost=float(cost),
                        mem_gb=2.5 if key == "centralized_rf" else 1.5,
                        outputs=[
                            f"reports/baselines/*_{tag}_*",
                            f"federated/reports/*_{tag}_*",
                        ],
                        primary=[f"reports/baselines/*_{tag}_*.json"],
                        meta={"approach": key},
                    )
                )

        if "kappa" in settings.groups:
            for level in cohorts["kappa_levels"]:
                for arm, short in KAPPA_ARMS.items():
                    job_id = f"kap-l{level['index']}-{short}-{st}"
                    tag = tag_for(job_id)
                    argv = [
                        "federated/scripts/baselines/run_kappa_sweep.py",
                        "--execute",
                        "--levels", str(level["index"]),
                        "--arms", arm,
                        "--seeds", str(seed),
                        "--rounds", str(settings.rounds),
                        "--drl-local-timesteps", str(settings.local_steps),
                        *common_eval,
                        "--tag", tag,
                        "--device", settings.device,
                        # Turns on the state-dependence probe (Fig. 8).
                        "--revision-protocol",
                    ]
                    jobs.append(
                        Job(
                            id=job_id,
                            group="kappa",
                            seed=int(seed),
                            tag=tag,
                            argv=argv,
                            cost=fed_cost(settings.rounds, k_r8, settings, per_round_eval=(arm == "plain_fedavg")),
                            mem_gb=1.5,
                            outputs=[
                                f"reports/baselines/revision_kappa_schedule_{tag}.json",
                                f"federated/reports/*_{tag}_*",
                            ],
                            primary=[f"reports/baselines/revision_kappa_schedule_{tag}.json"],
                            meta={"level": int(level["index"]), "kappa": level["kappa"], "arm": arm},
                        )
                    )

        if "fedprox" in settings.groups:
            for mu in settings.prox_mus:
                job_id = f"prox-{mu_tag(mu)}-{st}"
                tag = tag_for(job_id)
                argv = [
                    "federated/scripts/baselines/run_fedprox_drl_sweep.py",
                    "--execute",
                    "--mus", repr(float(mu)),
                    "--seeds", str(seed),
                    "--rounds", str(settings.rounds),
                    "--drl-local-timesteps", str(settings.local_steps),
                    *common_eval,
                    "--tag", tag,
                    "--device", settings.device,
                ]
                jobs.append(
                    Job(
                        id=job_id,
                        group="fedprox",
                        seed=int(seed),
                        tag=tag,
                        argv=argv,
                        cost=fed_cost(settings.rounds, k_rb5, settings, per_round_eval=True),
                        mem_gb=1.5,
                        outputs=[
                            f"reports/baselines/revision_fedprox_drl_schedule_{tag}.json",
                            f"federated/reports/*_{tag}_*",
                        ],
                        primary=[f"reports/baselines/revision_fedprox_drl_schedule_{tag}.json"],
                        meta={"mu": float(mu)},
                    )
                )

        if "fog" in settings.groups:
            job_id = f"fog-{st}"
            tag = tag_for(job_id)
            argv = [
                "federated/scripts/baselines/run_fog_controls.py",
                "--execute",
                "--seeds", str(seed),
                "--rounds", str(settings.rounds),
                "--drl-local-timesteps", str(settings.local_steps),
                *common_eval,
                "--tag", tag,
                "--device", settings.device,
            ]
            pooled = n_fogs_rb5 * (
                settings.local_steps
                + settings.eval_episodes * settings.max_steps_episode * EVAL_FACTOR
            )
            jobs.append(
                Job(
                    id=job_id,
                    group="fog",
                    seed=int(seed),
                    tag=tag,
                    argv=argv,
                    cost=float(pooled + fed_cost(settings.rounds, k_rb5, settings, per_round_eval=False)),
                    mem_gb=1.5,
                    outputs=[
                        f"reports/baselines/revision_fog_controls_{tag}.json",
                        f"federated/reports/*_{tag}_*",
                    ],
                    primary=[f"reports/baselines/revision_fog_controls_{tag}.json"],
                    meta={},
                )
            )

        if "supervised" in settings.groups:
            for cfg in SUPERVISED:
                job_id = f"sup-{cfg['key']}-{st}"
                tag = tag_for(job_id)
                argv = [
                    "federated/scripts/run_hfl_training.py",
                    "--modes", cfg["mode"],
                    "--local-model", cfg["model"],
                    "--seed", str(seed),
                    "--rounds", str(settings.rounds),
                    "--device", settings.device,
                    *cfg["extra"],
                ]
                per_round = 2_000.0 if cfg["model"] == "mlp" else 20_000.0
                jobs.append(
                    Job(
                        id=job_id,
                        group="supervised",
                        seed=int(seed),
                        tag=tag,
                        argv=argv,
                        cost=per_round * settings.rounds,
                        mem_gb=2.0,
                        outputs=[f"federated/reports/*_{tag}_*"],
                        primary=[f"federated/reports/*_{tag}_*.json"],
                        meta={"config": cfg["key"], "mode": cfg["mode"], "model": cfg["model"]},
                    )
                )
    ids = [job.id for job in jobs]
    if len(ids) != len(set(ids)):
        raise SystemExit("Internal error: duplicate job ids.")
    return jobs


def order_jobs(jobs: List[Job], how: str) -> List[Job]:
    """Launch order.

    ``seed-first`` (default) finishes every table for the first seed before
    starting the next one, longest jobs first inside a seed, so the periodic
    tables are complete early and only their intervals tighten later.
    ``longest-first`` minimizes total time on many cores.
    """
    if how == "longest-first":
        return sorted(jobs, key=lambda j: -j.cost)
    seed_rank = {}
    for job in jobs:
        seed_rank.setdefault(job.seed, len(seed_rank))
    return sorted(jobs, key=lambda j: (seed_rank[j.seed], -j.cost))
