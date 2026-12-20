"""Process-level switches shared by the training entry points.

They read environment variables, so an unattended run (for example the VM
runner in ``vm/``) can turn off interactive output without new CLI flags.
"""

from __future__ import annotations

import os
import re

_OFF = {"0", "false", "no", "off"}


def env_flag(name: str, default: bool = True) -> bool:
    """Boolean environment switch. Unset returns ``default``."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in _OFF


def progress_bar_enabled() -> bool:
    """Whether Stable-Baselines3 may draw a progress bar.

    ``FL_DRL_PROGRESS_BAR=0`` turns it off. It is also off when ``tqdm`` or
    ``rich`` is missing: SB3 raises ``ImportError`` in that case instead of
    training without a bar.
    """
    if not env_flag("FL_DRL_PROGRESS_BAR", True):
        return False
    try:
        import rich  # noqa: F401
        import tqdm  # noqa: F401
    except Exception:
        return False
    return True


def report_run_tag() -> str:
    """Suffix from ``FL_REPORT_TAG`` for training-loop report names.

    The VM runner sets it to the job id, so two jobs that run at the same
    time never write the same report file. Empty when the variable is unset.
    """
    raw = os.environ.get("FL_REPORT_TAG", "").strip()
    if not raw:
        return ""
    return "_" + re.sub(r"[^A-Za-z0-9_-]+", "-", raw)
