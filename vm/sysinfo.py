"""Machine facts the runner needs: cores, memory, OneDrive, sleep, git."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

# Where --save-dir auto puts the results on the Windows VM: its Desktop
# ("Bureau"), which OneDrive for Business syncs. Off that VM, auto falls back
# to Bureau/Desktop inside the detected OneDrive folder, then to its root.
VM_SAVE_ROOT = Path(r"C:\Users\1933358\OneDrive - Cesi\Bureau")

# Folder created in the save root; it holds one subfolder per campaign.
SAVE_SUBDIR = Path("Malware-Detection-FL-DRL-IoT-DT-results")

IS_WINDOWS = os.name == "nt"


def cpu_counts() -> Dict[str, int]:
    logical = os.cpu_count() or 1
    physical = logical
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        pass
    return {"logical": int(logical), "physical": int(physical)}


def default_workers() -> int:
    """One single-threaded job per physical core, keeping one core free above four."""
    counts = cpu_counts()
    physical = counts["physical"]
    if physical >= 4:
        return physical - 1
    return max(1, physical)


def memory_gb() -> Dict[str, Optional[float]]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {"total": vm.total / 2**30, "available": vm.available / 2**30}
    except Exception:
        return {"total": None, "available": None}


def onedrive_roots() -> List[Path]:
    """OneDrive folders on this machine, business accounts first.

    Windows sets ``OneDriveCommercial`` (work or school), ``OneDriveConsumer``
    (personal) and ``OneDrive`` (whichever was set up first).
    """
    found: List[Path] = []
    for var in ("OneDriveCommercial", "OneDrive", "OneDriveConsumer"):
        value = os.environ.get(var)
        if value and Path(value).is_dir() and Path(value) not in found:
            found.append(Path(value))
    home = Path.home()
    try:
        for candidate in sorted(home.glob("OneDrive*")):
            if candidate.is_dir() and candidate not in found:
                found.append(candidate)
    except Exception:
        pass
    # macOS keeps OneDrive under ~/Library/CloudStorage.
    cloud = home / "Library" / "CloudStorage"
    if cloud.is_dir():
        for candidate in sorted(cloud.glob("OneDrive*")):
            if candidate.is_dir() and candidate not in found:
                found.append(candidate)
    return found


def auto_save_root() -> Optional[Path]:
    """The VM's OneDrive Desktop, else Bureau/Desktop in OneDrive, else the OneDrive root."""
    if VM_SAVE_ROOT.is_dir():
        return VM_SAVE_ROOT
    roots = onedrive_roots()
    for root in roots:
        for desktop in ("Bureau", "Desktop"):
            if (root / desktop).is_dir():
                return root / desktop
    return roots[0] if roots else None


def resolve_save_dir(value: Optional[str]) -> Optional[Path]:
    """Folder that receives one subfolder per campaign.

    ``auto``: ``<auto_save_root()>/Malware-Detection-FL-DRL-IoT-DT-results``,
    which on the VM is
    ``C:\\Users\\1933358\\OneDrive - Cesi\\Bureau\\Malware-Detection-FL-DRL-IoT-DT-results``.
    Any other text is used as the folder itself. ``none``: no copy.
    """
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "off", "no"}:
        return None
    if text.lower() == "auto":
        root = auto_save_root()
        if root is None:
            raise SystemExit(
                f"--save-dir auto: neither {VM_SAVE_ROOT} nor any OneDrive folder "
                "exists on this machine. Sign in to OneDrive or pass --save-dir <folder>."
            )
        return root / SAVE_SUBDIR
    return Path(os.path.expandvars(os.path.expanduser(text)))


def git_available() -> bool:
    return shutil.which("git") is not None


def git_head(repo: Path = REPO_ROOT) -> Dict[str, Any]:
    if not git_available() or not (repo / ".git").exists():
        return {"commit": None, "branch": None, "dirty": None}
    def _run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=str(repo), capture_output=True, text=True, timeout=20
            ).stdout.strip()
        except Exception:
            return ""
    return {
        "commit": _run("rev-parse", "HEAD") or None,
        "branch": _run("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(_run("status", "--porcelain", "--untracked-files=no")),
    }


def host_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpus": cpu_counts(),
        "memory_gb": memory_gb(),
    }
    for module in ("torch", "stable_baselines3", "gymnasium", "numpy", "pandas", "sklearn"):
        try:
            mod = __import__(module)
            info[module] = getattr(mod, "__version__", "?")
        except Exception as exc:  # pragma: no cover - reported, not raised
            info[module] = f"missing ({type(exc).__name__})"
    return info


class KeepAwake:
    """Ask Windows not to sleep while jobs run. No effect elsewhere."""

    _ES_CONTINUOUS = 0x80000000
    _ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self) -> "KeepAwake":
        if IS_WINDOWS:
            try:
                import ctypes

                ctypes.windll.kernel32.SetThreadExecutionState(
                    self._ES_CONTINUOUS | self._ES_SYSTEM_REQUIRED
                )
            except Exception:
                pass
        return self

    def __exit__(self, *exc: Any) -> None:
        if IS_WINDOWS:
            try:
                import ctypes

                ctypes.windll.kernel32.SetThreadExecutionState(self._ES_CONTINUOUS)
            except Exception:
                pass


def long_paths_enabled() -> Optional[bool]:
    """Windows MAX_PATH lift (registry LongPathsEnabled). None off Windows."""
    if not IS_WINDOWS:
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        ) as key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
            return bool(value)
    except Exception:
        return False


def child_env(threads: int = 1, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment for one job: one math thread, no progress bars, UTF-8 output."""
    env = os.environ.copy()
    root = str(REPO_ROOT)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[var] = str(int(threads))
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            # Windows writes redirected output in the ANSI code page unless
            # told otherwise; the scripts print kappa, arrows and dashes.
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "FL_DRL_PROGRESS_BAR": "0",
            "TQDM_DISABLE": "1",
            "MPLBACKEND": "Agg",
        }
    )
    if extra:
        env.update(extra)
    return env


def bench(steps: int = 3000, seed: int = 0) -> Dict[str, Any]:
    """Local DQN training speed on one client, one math thread, in env steps per second."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["FL_DRL_PROGRESS_BAR"] = "0"
    import torch

    torch.set_num_threads(1)
    from federated.client.local_drl_fedavg import train_one_client_sb3_fedavg
    from federated.client.partition import load_clean_dataframe, partition_by_src_ip
    from federated.drl_gateway.prep import build_scaled_device_splits, resolve_feature_columns
    from federated.orchestration.hfl_simulation import select_useful_clients

    frame = load_clean_dataframe()
    clients = partition_by_src_ip(frame, min_flows=300)
    ids = select_useful_clients(
        clients, max_clients=8, mode="realistic_balanced", one_class_to_mixed_ratio=1.5
    )
    selected = {cid: clients[cid] for cid in ids}
    cols = resolve_feature_columns(selected)
    train, _val, _test, meta, _scaler = build_scaled_device_splits(selected, cols)
    cid = ids[0]
    started = time.perf_counter()
    train_one_client_sb3_fedavg(
        cid,
        {cid: train[cid]},
        {cid: meta[cid]},
        cols,
        algo="DQN",
        client_slot=0,
        n_client_slots=len(ids),
        initial_policy_state_dict=None,
        device="cpu",
        seed=int(seed),
        total_timesteps=int(steps),
        augment_target_minority_frac=0.0,
        max_steps_episode=2000,
    )
    elapsed = time.perf_counter() - started
    return {"steps": int(steps), "seconds": elapsed, "steps_per_second": steps / elapsed}
