"""Copy a campaign folder to its save location, and back; optional git commits.

The save location is a plain folder, normally inside OneDrive, so the
OneDrive client uploads it. Copies never delete anything at the
destination. Files are written under a temporary name and renamed, so a
reader (or the OneDrive client) never sees a half-written file.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

SKIP_NAMES = {".lock", "STOP", "STOP_NOW"}
SKIP_SUFFIXES = {".part", ".tmp"}
# raw/ holds a notebook job's files only until the runner moves them into
# outputs/<job>/; LaTeX build by-products are rebuilt at every save.
SKIP_TOP_DIRS = {"raw", "__pycache__"}
SKIP_TEX_SUFFIXES = {".aux", ".log", ".out"}


def _skip_rel(rel: Path) -> bool:
    parts = rel.parts
    if not parts:
        return True
    if parts[0] in SKIP_TOP_DIRS or "__pycache__" in parts:
        return True
    if rel.name in SKIP_NAMES or rel.suffix in SKIP_SUFFIXES:
        return True
    return parts[0] == "tex" and rel.suffix in SKIP_TEX_SUFFIXES


def saved_files(root: Path):
    """Files of a campaign folder that are worth keeping, as (absolute, relative) pairs."""
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root)
            if not _skip_rel(rel):
                yield path, rel


def _needs_copy(src: Path, dst: Path) -> bool:
    try:
        s = src.stat()
    except FileNotFoundError:
        return False
    try:
        d = dst.stat()
    except FileNotFoundError:
        return True
    return s.st_size != d.st_size or s.st_mtime > d.st_mtime + 1.0


def _copy_atomic(src: Path, dst: Path, retries: int = 4) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(retries):
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return True
        except PermissionError:
            # OneDrive or an antivirus can hold a file for a moment.
            time.sleep(1.5 * (attempt + 1))
        except FileNotFoundError:
            return False
    try:
        tmp.unlink()
    except Exception:
        pass
    return False


def mirror(src_root: Path, dst_root: Path, log: Optional[Callable[[str], None]] = None) -> Dict[str, int]:
    """Copy new or changed files from ``src_root`` to ``dst_root``."""
    copied = failed = 0
    for src, rel in saved_files(src_root):
        dst = dst_root / rel
        if not _needs_copy(src, dst):
            continue
        if _copy_atomic(src, dst):
            copied += 1
        else:
            failed += 1
            if log:
                log(f"save: could not copy {src} -> {dst}")
    return {"copied": copied, "failed": failed}


def restore(saved_root: Path, local_root: Path) -> int:
    """Copy back files that exist in the save location but not locally.

    Local files are never overwritten: the local folder is the one being
    written to, so it is at least as new as the saved copy.
    """
    restored = 0
    for src, rel in saved_files(saved_root):
        dst = local_root / rel
        if dst.exists():
            continue
        if _copy_atomic(src, dst):
            restored += 1
    return restored


class GitSaver:
    """Commit the campaign folder after each save, and push if asked.

    Only the campaign folder is staged, never the rest of the tree.
    """

    def __init__(self, repo: Path, paths: List[Path], push: bool, remote: str, branch: Optional[str], log: Callable[[str], None]):
        self.repo = repo
        self.paths = paths
        self.push = push
        self.remote = remote
        self.branch = branch
        self.log = log
        self.enabled = shutil.which("git") is not None and (repo / ".git").exists()
        if not self.enabled:
            log("git: not available or not a git checkout; results are saved by copy only.")

    def _git(self, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-c", "user.name=vm-runner", "-c", "user.email=vm-runner@localhost", *args],
            cwd=str(self.repo),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def commit(self, message: str) -> bool:
        if not self.enabled:
            return False
        repo = self.repo.resolve()
        rels = [str(p.resolve().relative_to(repo)) for p in self.paths if p.exists()]
        files = [
            (root.resolve() / rel).relative_to(repo).as_posix()
            for root in self.paths
            for _abs, rel in saved_files(root)
        ]
        if not files:
            return False
        # vm_runs/ is ignored by default, hence --force; the explicit file
        # list keeps the lock, stop files and raw/ out of the history.
        listing = self.repo / ".git" / "vm_runner_pathspec.txt"
        listing.write_text("\n".join(files) + "\n", encoding="utf-8")
        add = self._git("add", "--force", f"--pathspec-from-file={listing}")
        if add.returncode != 0:
            self.log(f"git add failed: {add.stderr.strip()[:300]}")
            return False
        staged = self._git("diff", "--cached", "--quiet", "--", *rels)
        if staged.returncode == 0:
            return False  # nothing new
        done = self._git("commit", "--no-verify", "-m", message, "--", *rels)
        if done.returncode != 0:
            self.log(f"git commit failed: {done.stderr.strip()[:300]}")
            return False
        if self.push:
            args = ["push", self.remote]
            if self.branch:
                args.append(f"HEAD:{self.branch}")
            pushed = self._git(*args, timeout=600)
            if pushed.returncode != 0:
                self.log(f"git push failed (results stay committed locally): {pushed.stderr.strip()[:300]}")
        return True
