"""Campaign settings: which experiments, how many seeds, and what budgets.

A campaign is one folder under ``vm_runs/``. Its settings are written once,
on the first ``run``, and a later ``run`` of the same campaign must use the
same settings, so results from different budgets are never mixed in one
table.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from federated.revision_protocol import (
    REVISION_CENTRAL_TIMESTEPS,
    REVISION_DRL_LOCAL_TIMESTEPS,
    REVISION_FED_ROUNDS,
    REVISION_SEEDS,
    REVISION_WINDOW,
)

# Every experiment family the runner knows. ``--groups`` picks a subset.
GROUPS: tuple[str, ...] = (
    "central_nb",  # centralized DQN/PPO/A2C, notebook runner (Tables 8-9)
    "run_all",  # RB5 comparison matrix: RF, MLP HFL, DRL baselines (Table 13)
    "kappa",  # fixed R8 pool, mixed clients collapsed (Table 12, Figs 7-9)
    "fedprox",  # client-side proximal term on the DRL trainer (Fig 10)
    "fog",  # fog-pooled detectors and the two-fog arm (Table 13 row)
    "supervised",  # MLP regimes and sequence models (Tables 10-11)
)

# The four values named in the review. mu = 0 is plain averaging, taken
# from the run_all parameter-averaging jobs rather than retrained.
REVISION_PROX_MUS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)


@dataclass
class Settings:
    campaign: str
    profile: str
    seeds: List[int]
    rounds: int
    local_steps: int
    central_steps: int
    eval_episodes: int
    max_steps_episode: int
    nb_eval_steps: int
    finetune_steps: int
    groups: List[str]
    prox_mus: List[float]
    window: int = REVISION_WINDOW
    device: str = "cpu"
    rf_estimators: int = 300
    notes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Settings":
        known = {k: raw[k] for k in Settings.__dataclass_fields__ if k in raw}
        return Settings(**known)

    def comparable(self) -> Dict[str, Any]:
        """The fields that change results. Two runs of one campaign must agree on these."""
        out = self.to_dict()
        out.pop("notes", None)
        out.pop("campaign", None)
        return out


PROFILES: Dict[str, Dict[str, Any]] = {
    # The schedule in federated/revision_protocol.py.
    "revision": dict(
        seeds=list(REVISION_SEEDS),
        rounds=REVISION_FED_ROUNDS,
        local_steps=REVISION_DRL_LOCAL_TIMESTEPS,
        central_steps=REVISION_CENTRAL_TIMESTEPS,
        eval_episodes=12,
        max_steps_episode=2000,
        nb_eval_steps=10_000,
        finetune_steps=3000,
        groups=list(GROUPS),
        prox_mus=list(REVISION_PROX_MUS),
    ),
    # Every job once, on budgets small enough to finish in minutes. Use it
    # on a new machine before the full schedule. Its numbers mean nothing.
    "smoke": dict(
        seeds=[0],
        rounds=1,
        local_steps=256,
        central_steps=512,
        eval_episodes=1,
        max_steps_episode=40,
        nb_eval_steps=200,
        finetune_steps=64,
        groups=list(GROUPS),
        prox_mus=[1e-2],
    ),
    # One seed at a tenth of the revision budget: a first look at every
    # table within hours. Not for the paper.
    "pilot": dict(
        seeds=[0],
        rounds=10,
        local_steps=10_000,
        central_steps=100_000,
        eval_episodes=4,
        max_steps_episode=2000,
        nb_eval_steps=5000,
        finetune_steps=3000,
        groups=list(GROUPS),
        prox_mus=list(REVISION_PROX_MUS),
    ),
}

_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,23}$")


def check_campaign_name(name: str) -> str:
    """Short and filesystem-safe: it is part of every report name and OneDrive path."""
    if not _NAME_OK.match(name):
        raise SystemExit(
            f"Campaign name {name!r}: use 1-24 letters, digits or '-', starting "
            "with a letter or digit (it is part of every output file name)."
        )
    return name


def build_settings(campaign: str, profile: str, overrides: Dict[str, Any]) -> Settings:
    if profile not in PROFILES:
        raise SystemExit(f"Unknown profile {profile!r}; pick one of {sorted(PROFILES)}.")
    values = dict(PROFILES[profile])
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
    unknown = sorted(set(values["groups"]) - set(GROUPS))
    if unknown:
        raise SystemExit(f"Unknown group(s) {unknown}; known: {list(GROUPS)}.")
    values["seeds"] = [int(s) for s in values["seeds"]]
    values["prox_mus"] = [float(m) for m in values["prox_mus"]]
    return Settings(campaign=check_campaign_name(campaign), profile=profile, **values)
