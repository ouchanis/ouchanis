"""Run the revision experiments unattended on one machine (Windows or Linux).

    python -m vm.runner doctor
    python -m vm.runner run --campaign rev --profile revision --save-dir auto
    python -m vm.runner status --campaign rev
    python -m vm.runner stop --campaign rev            # finish running jobs, start no new one
    python -m vm.runner collect --campaign rev --pdf   # rebuild tables/figures now

What ``run`` does:

* builds the job list once (one job = one experiment cell and one seed) and
  keeps it in ``vm_runs/<campaign>/``;
* runs up to ``--workers`` jobs at a time, each with one math thread;
* skips finished jobs on restart, so a stopped or crashed campaign
  continues where it stopped (``run`` again with the same campaign name);
* after every finished job and every ``--save-every`` minutes: aggregates
  the results, rewrites the LaTeX tables and TikZ figures, rewrites
  STATUS.md, and copies the campaign folder to ``--save-dir`` (OneDrive by
  default). ``--git`` also commits it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vm import sysinfo  # noqa: E402
from vm.jobs import Job, build_jobs, order_jobs, resolve_cohorts  # noqa: E402
from vm.saver import GitSaver, mirror, restore  # noqa: E402
from vm.settings import GROUPS, PROFILES, Settings, build_settings, check_campaign_name  # noqa: E402

RUNS_DIR = REPO_ROOT / "vm_runs"
DEFAULT_SEC_PER_STEP = 1.0 / 400.0  # measured on the authors' runs before any job finishes


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def hours(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


# ---------------------------------------------------------------- campaign


class Campaign:
    def __init__(self, name: str):
        self.name = check_campaign_name(name)
        self.dir = RUNS_DIR / self.name
        self.state_dir = self.dir / "state"
        self.log_dir = self.dir / "logs"
        self.out_dir = self.dir / "outputs"
        self.settings_path = self.dir / "campaign.json"
        self.jobs_path = self.dir / "jobs.json"
        self.runner_log = self.dir / "runner.log"

    def exists(self) -> bool:
        return self.settings_path.is_file() and self.jobs_path.is_file()

    def settings(self) -> Settings:
        return Settings.from_dict(_read_json(self.settings_path)["settings"])

    def jobs(self) -> List[Job]:
        return [Job.from_dict(raw) for raw in _read_json(self.jobs_path, [])]

    def states(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if self.state_dir.is_dir():
            for path in self.state_dir.glob("*.json"):
                data = _read_json(path)
                if isinstance(data, dict):
                    out[path.stem] = data
        return out

    def write_state(self, job_id: str, state: Dict[str, Any]) -> None:
        _write_json(self.state_dir / f"{job_id}.json", state)

    def log(self, message: str) -> None:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self.runner_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass


class CampaignLock:
    """One runner per campaign folder. A lock left by a dead process is taken over."""

    def __init__(self, path: Path):
        self.path = path
        self.owned = False

    def acquire(self) -> None:
        info = _read_json(self.path)
        if isinstance(info, dict) and info.get("host") == sysinfo.host_info()["hostname"]:
            pid = int(info.get("pid", -1))
            if pid != os.getpid() and _pid_alive(pid):
                raise SystemExit(
                    f"Campaign already running (pid {pid}, since {info.get('started')}). "
                    "Use `status`, or `stop` it first."
                )
        _write_json(self.path, {"pid": os.getpid(), "host": sysinfo.host_info()["hostname"], "started": now()})
        self.owned = True

    def release(self) -> None:
        if self.owned:
            try:
                self.path.unlink()
            except Exception:
                pass
            self.owned = False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        name = (psutil.Process(pid).name() or "").lower()
        return "python" in name
    except Exception:
        return True  # cannot tell: be safe


# ---------------------------------------------------------------- setup


def settings_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "seeds": args.seeds,
        "rounds": args.rounds,
        "local_steps": args.local_steps,
        "central_steps": args.central_steps,
        "eval_episodes": args.eval_episodes,
        "max_steps_episode": args.max_steps_episode,
        "groups": args.groups,
        "prox_mus": args.mus,
    }


def prepare_campaign(campaign: Campaign, args: argparse.Namespace) -> Settings:
    requested = build_settings(campaign.name, args.profile, settings_overrides(args))
    if campaign.exists():
        current = campaign.settings()
        explicit = args.profile_given or any(v is not None for v in settings_overrides(args).values())
        if explicit and current.comparable() != requested.comparable():
            raise SystemExit(
                f"Campaign '{campaign.name}' was created with other settings "
                f"(profile {current.profile}). Results from different budgets cannot "
                "share one table: use a new --campaign name, or run without "
                "profile/budget flags to continue it."
            )
        return current
    campaign.dir.mkdir(parents=True, exist_ok=True)
    campaign.log(f"planning campaign '{campaign.name}' (profile {requested.profile}) ...")
    cohorts = resolve_cohorts(requested, campaign.dir)
    jobs = build_jobs(requested, campaign.dir, cohorts)
    _write_json(
        campaign.settings_path,
        {
            "settings": requested.to_dict(),
            "cohorts": cohorts,
            "created": now(),
            "host": sysinfo.host_info(),
            "code": sysinfo.git_head(),
        },
    )
    _write_json(campaign.jobs_path, [job.to_dict() for job in jobs])
    campaign.log(f"planned {len(jobs)} jobs")
    return requested


# ---------------------------------------------------------------- estimates


def seconds_per_unit(jobs: List[Job], states: Dict[str, Dict[str, Any]]) -> float:
    rates = [
        float(st["elapsed_seconds"]) / float(job.cost)
        for job in jobs
        for st in [states.get(job.id) or {}]
        if st.get("status") == "done" and job.cost > 50_000 and st.get("elapsed_seconds")
    ]
    if rates:
        return statistics.median(rates)
    bench = _read_json(RUNS_DIR / "bench.json") or {}
    if bench.get("steps_per_second"):
        return 1.0 / float(bench["steps_per_second"])
    return DEFAULT_SEC_PER_STEP


def eta_seconds(jobs: List[Job], states: Dict[str, Dict[str, Any]], workers: int, running_elapsed: Dict[str, float]) -> Optional[float]:
    spu = seconds_per_unit(jobs, states)
    remaining: List[float] = []
    for job in jobs:
        st = states.get(job.id) or {}
        if st.get("status") in ("done", "failed"):
            continue
        expected = job.cost * spu
        remaining.append(max(expected - running_elapsed.get(job.id, 0.0), 0.0))
    if not remaining:
        return 0.0
    return max(sum(remaining) / max(workers, 1), max(remaining))


# ---------------------------------------------------------------- status


def status_text(campaign: Campaign, jobs: List[Job], states: Dict[str, Dict[str, Any]], workers: int, running: Dict[str, "Running"], save_dir: Optional[Path]) -> str:
    settings = campaign.settings()
    counts: Dict[str, Dict[str, int]] = {}
    for job in jobs:
        st = (states.get(job.id) or {}).get("status", "pending")
        if job.id in running:
            st = "running"
        row = counts.setdefault(job.group, {"done": 0, "running": 0, "pending": 0, "failed": 0})
        row[st if st in row else "pending"] += 1
    total = {k: sum(r[k] for r in counts.values()) for k in ("done", "running", "pending", "failed")}
    elapsed = {jid: time.time() - r.started for jid, r in running.items()}
    eta = eta_seconds(jobs, states, workers, elapsed)
    spu = seconds_per_unit(jobs, states)
    lines = [
        f"# Campaign `{campaign.name}` ({settings.profile})",
        "",
        f"Updated {now()} on {sysinfo.host_info()['hostname']}.",
        f"Seeds {settings.seeds}; {settings.rounds} rounds; {settings.local_steps:,} DRL steps per client per round; "
        f"{settings.central_steps:,} centralized steps.",
        "",
        f"**{total['done']} / {len(jobs)} jobs done**, {total['running']} running, "
        f"{total['pending']} waiting, {total['failed']} failed. Workers: {workers}.",
        f"Estimated time left: {hours(eta)} (measured speed {1.0 / spu:,.0f} env steps/s per job).",
        f"Saved to: {save_dir if save_dir else 'local folder only'}.",
        "",
        "| Group | Done | Running | Waiting | Failed |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        if group in counts:
            r = counts[group]
            lines.append(f"| {group} | {r['done']} | {r['running']} | {r['pending']} | {r['failed']} |")
    if running:
        lines += ["", "## Running", "", "| Job | Started | Elapsed | Peak memory |", "|---|---|---:|---:|"]
        for jid, r in sorted(running.items()):
            lines.append(f"| {jid} | {r.started_iso} | {hours(time.time() - r.started)} | {r.peak_rss_gb:.1f} GB |")
    failed = [(j, states[j.id]) for j in jobs if (states.get(j.id) or {}).get("status") == "failed"]
    if failed:
        lines += ["", "## Failed (rerun with --retry-failed)", "", "| Job | Attempts | Last lines of the log |", "|---|---:|---|"]
        for job, st in failed:
            tail = " / ".join((st.get("log_tail") or [])[-2:]).replace("|", "\\|")[:200]
            lines.append(f"| {job.id} | {st.get('attempts')} | {tail} |")
    done = sorted(
        ((j, states[j.id]) for j in jobs if (states.get(j.id) or {}).get("status") == "done"),
        key=lambda pair: pair[1].get("finished", ""),
    )
    if done:
        lines += ["", "## Last finished", "", "| Job | Finished | Took |", "|---|---|---:|"]
        for job, st in done[-10:][::-1]:
            lines.append(f"| {job.id} | {st.get('finished')} | {hours(st.get('elapsed_seconds'))} |")
    lines += ["", "Tables and figures: `tex/` (open `tex/preview.pdf` if built). Results: `summary/results.json`."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run loop


@dataclass
class Running:
    job: Job
    proc: subprocess.Popen
    log_fh: Any
    started: float
    started_iso: str
    attempt: int
    peak_rss_gb: float = 0.0
    last_sample: float = field(default=0.0)


class Runner:
    def __init__(self, campaign: Campaign, args: argparse.Namespace):
        self.c = campaign
        self.args = args
        self.workers = int(args.workers) if str(args.workers) != "auto" else sysinfo.default_workers()
        self.save_dir = sysinfo.resolve_save_dir(args.save_dir)
        self.remote = (self.save_dir / campaign.name) if self.save_dir else None
        self.git = (
            GitSaver(REPO_ROOT, [campaign.dir], push=args.git_push, remote=args.git_remote, branch=args.git_branch, log=campaign.log)
            if (args.git or args.git_push)
            else None
        )
        self.jobs = campaign.jobs()
        self.states = campaign.states()
        self.warn_path_length()
        self.running: Dict[str, Running] = {}
        self.stop_requested = False
        self.kill_requested = False
        self.last_save = time.time()
        self.last_status = 0.0

    def warn_path_length(self) -> None:
        """Windows refuses paths over 260 characters unless long paths are enabled."""
        if self.remote is None or not sysinfo.IS_WINDOWS or sysinfo.long_paths_enabled():
            return
        # The campaign name appears in the job folder and in report names.
        longest = len(str(self.remote)) + 1 + 140 + 2 * max(len(self.c.name) - 8, 0)
        if longest > 259:
            self.c.log(
                f"warning: saved paths may reach {longest} characters (Windows limit 260). "
                "Use a shorter --campaign name or --save-dir, or enable long paths."
            )

    # -- signals and stop files
    def install_signals(self) -> None:
        def handler(signum, _frame):
            self.stop_requested = True
            self.kill_requested = True
            self.c.log(f"signal {signum}: stopping (running jobs are stopped and rerun next time)")

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, handler)

    def check_stop_files(self) -> None:
        if (self.c.dir / "STOP_NOW").exists():
            self.stop_requested = self.kill_requested = True
        elif (self.c.dir / "STOP").exists() and not self.stop_requested:
            self.stop_requested = True
            self.c.log("STOP file found: no new job will start; waiting for running jobs")

    # -- job lifecycle
    def pending(self) -> List[Job]:
        order = order_jobs(self.jobs, self.args.order)
        out = []
        for job in order:
            st = self.states.get(job.id) or {}
            if job.id in self.running or st.get("status") in ("done", "failed"):
                continue
            out.append(job)
        return out

    def launch(self, job: Job) -> None:
        st = self.states.get(job.id) or {}
        attempt = int(st.get("attempts", 0)) + 1
        self.c.log_dir.mkdir(parents=True, exist_ok=True)
        log_fh = (self.c.log_dir / f"{job.id}.log").open("ab")
        cmd = [sys.executable, *job.argv]
        log_fh.write(f"\n===== {now()} attempt {attempt}: {' '.join(cmd)}\n".encode("utf-8"))
        log_fh.flush()
        kwargs: Dict[str, Any] = {}
        if sysinfo.IS_WINDOWS:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=sysinfo.child_env(self.args.threads, {"FL_REPORT_TAG": job.tag}),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            **kwargs,
        )
        if not sysinfo.IS_WINDOWS:
            try:
                os.setpriority(os.PRIO_PROCESS, proc.pid, 10)
            except Exception:
                pass
        self.running[job.id] = Running(job, proc, log_fh, time.time(), now(), attempt)
        self.states[job.id] = {**st, "status": "running", "attempts": attempt, "started": now(), "pid": proc.pid}
        self.c.write_state(job.id, self.states[job.id])
        self.c.log(f"start {job.id} (attempt {attempt}, pid {proc.pid}, {len(self.running)}/{self.workers} slots)")

    def sample_memory(self) -> None:
        try:
            import psutil
        except Exception:
            return
        for r in self.running.values():
            if time.time() - r.last_sample < 5:
                continue
            r.last_sample = time.time()
            try:
                proc = psutil.Process(r.proc.pid)
                rss = proc.memory_info().rss + sum(ch.memory_info().rss for ch in proc.children(recursive=True))
                r.peak_rss_gb = max(r.peak_rss_gb, rss / 2**30)
            except Exception:
                pass

    def collect_outputs(self, job: Job) -> List[str]:
        dest = self.c.out_dir / job.id
        dest.mkdir(parents=True, exist_ok=True)
        moved: List[str] = []
        for pattern in job.outputs:
            for src in sorted(REPO_ROOT.glob(pattern)):
                if not src.is_file():
                    continue
                target = dest / src.name
                shutil.copy2(src, target)
                if not self.args.keep_originals:
                    try:
                        src.unlink()
                    except Exception:
                        pass
                moved.append(src.name)
        return moved

    def finish(self, r: Running, returncode: int) -> None:
        job = r.job
        r.log_fh.close()
        elapsed = time.time() - r.started
        st = dict(self.states.get(job.id) or {})
        st.update({"returncode": returncode, "elapsed_seconds": elapsed, "finished": now(), "peak_rss_gb": round(r.peak_rss_gb, 2)})
        primary_ok = all(any(REPO_ROOT.glob(p)) for p in job.primary)
        if returncode == 0 and primary_ok:
            st["outputs"] = self.collect_outputs(job)
            st["status"] = "done"
            st["sec_per_unit"] = elapsed / job.cost if job.cost else None
            self.c.log(f"done  {job.id} in {hours(elapsed)} ({len(st['outputs'])} files)")
        else:
            reason = "no output file" if returncode == 0 else f"exit code {returncode}"
            st["log_tail"] = _tail(self.c.log_dir / f"{job.id}.log", 40)
            st["last_error"] = reason
            if self.kill_requested and returncode != 0:
                st["status"] = "pending"
                st["attempts"] = max(int(st.get("attempts", 1)) - 1, 0)  # an interruption is not a failure
                self.c.log(f"stop  {job.id} (interrupted, will rerun)")
            elif int(st.get("attempts", 1)) < self.args.max_attempts:
                st["status"] = "pending"
                self.c.log(f"FAIL  {job.id}: {reason}; will retry (log: logs/{job.id}.log)")
            else:
                st["status"] = "failed"
                self.c.log(f"FAIL  {job.id}: {reason}; giving up after {st.get('attempts')} attempts (log: logs/{job.id}.log)")
        self.states[job.id] = st
        self.c.write_state(job.id, st)
        del self.running[job.id]
        if st["status"] == "done":
            self.save(f"{job.id} done", commit=True)

    def kill_all(self) -> None:
        for r in list(self.running.values()):
            _kill_tree(r.proc.pid)
        deadline = time.time() + 30
        while self.running and time.time() < deadline:
            for jid, r in list(self.running.items()):
                rc = r.proc.poll()
                if rc is not None:
                    self.finish(r, rc)
            time.sleep(0.5)

    # -- saving
    def save(self, reason: str, commit: bool = False) -> None:
        """Rebuild tables, rewrite STATUS.md, copy to the save folder; commit if asked.

        Git commits happen when a job finishes and when the runner stops, not
        at every periodic save, so the history stays one commit per result.
        """
        try:
            self.refresh_outputs()
        except Exception:
            self.c.log("collect/LaTeX failed:\n" + traceback.format_exc())
        self.write_status()
        if self.remote is not None:
            try:
                result = mirror(self.c.dir, self.remote, log=self.c.log)
                if result["copied"] or result["failed"]:
                    self.c.log(f"saved to {self.remote}: {result['copied']} files" + (f", {result['failed']} failed" if result["failed"] else ""))
            except Exception:
                self.c.log("copy to save folder failed:\n" + traceback.format_exc())
        if self.git is not None and commit:
            try:
                self.git.commit(f"vm results ({self.c.name}): {reason}")
            except Exception:
                self.c.log("git save failed:\n" + traceback.format_exc())
        self.last_save = time.time()

    def refresh_outputs(self) -> None:
        refresh_tables(self.c, self.jobs, self.states, compile_pdf=self.args.pdf)

    def write_status(self) -> None:
        text = status_text(self.c, self.jobs, self.states, self.workers, self.running, self.remote)
        tmp = self.c.dir / "STATUS.md.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.c.dir / "STATUS.md")
        self.last_status = time.time()

    # -- main loop
    def loop(self) -> int:
        for name in ("STOP", "STOP_NOW"):
            try:
                (self.c.dir / name).unlink()
            except FileNotFoundError:
                pass
        for jid, st in list(self.states.items()):
            if st.get("status") == "running":  # left by a runner that died
                st["status"] = "pending"
                self.c.write_state(jid, st)
        if self.args.retry_failed:
            for jid, st in list(self.states.items()):
                if st.get("status") == "failed":
                    st.update({"status": "pending", "attempts": 0})
                    self.c.write_state(jid, st)
        n_done = sum(1 for j in self.jobs if (self.states.get(j.id) or {}).get("status") == "done")
        self.c.log(
            f"campaign '{self.c.name}': {n_done}/{len(self.jobs)} jobs already done; "
            f"{self.workers} workers; save every {self.args.save_every} min to {self.remote or 'local folder only'}"
        )
        self.save("start")
        reserve = float(self.args.mem_reserve_gb)
        with sysinfo.KeepAwake():
            while True:
                self.check_stop_files()
                for jid, r in list(self.running.items()):
                    rc = r.proc.poll()
                    if rc is not None:
                        self.finish(r, rc)
                if self.kill_requested:
                    self.kill_all()
                    break
                queue = self.pending()
                if not self.stop_requested:
                    while queue and len(self.running) < self.workers:
                        job = queue[0]
                        avail = sysinfo.memory_gb().get("available")
                        if self.running and avail is not None and avail < job.mem_gb + reserve:
                            break  # wait for memory
                        self.launch(queue.pop(0))
                if not self.running and (not queue or self.stop_requested):
                    break
                self.sample_memory()
                if time.time() - self.last_save >= 60 * float(self.args.save_every):
                    self.save("periodic save")
                elif time.time() - self.last_status >= 60:
                    self.write_status()
                time.sleep(2)
        left = [j.id for j in self.jobs if (self.states.get(j.id) or {}).get("status") != "done"]
        self.c.log("all jobs done" if not left else f"{len(left)} jobs not done; run again to continue")
        self.save("runner stopped" if self.stop_requested else "campaign finished", commit=True)
        return 0 if not left else 3


def _tail(path: Path, n: int) -> List[str]:
    try:
        data = path.read_bytes()[-20_000:].decode("utf-8", errors="replace")
        return [line.rstrip() for line in data.splitlines()[-n:]]
    except Exception:
        return []


def _kill_tree(pid: int) -> None:
    try:
        import psutil

        proc = psutil.Process(pid)
        for child in proc.children(recursive=True):
            try:
                child.kill()
            except Exception:
                pass
        proc.kill()
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass


def refresh_tables(campaign: Campaign, jobs: List[Job], states: Dict[str, Dict[str, Any]], compile_pdf: bool = False) -> List[Path]:
    from vm.collect import collect, write_results
    from vm.latex import write_all

    results = collect(campaign.dir, [j.to_dict() for j in jobs], states)
    write_results(campaign.dir, results)
    written = write_all(campaign.dir, results)
    if compile_pdf and shutil.which("pdflatex"):
        tex_dir = campaign.dir / "tex"
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "preview.tex"],
                cwd=str(tex_dir),
                capture_output=True,
                timeout=300,
            )
    return written


# ---------------------------------------------------------------- commands


def cmd_run(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    save_dir = sysinfo.resolve_save_dir(args.save_dir)
    if save_dir is not None and (save_dir / campaign.name).is_dir():
        n = restore(save_dir / campaign.name, campaign.dir)
        if n:
            campaign.log(f"restored {n} files from {save_dir / campaign.name}")
    prepare_campaign(campaign, args)
    lock = CampaignLock(campaign.dir / ".lock")
    lock.acquire()
    try:
        runner = Runner(campaign, args)
        runner.install_signals()
        return runner.loop()
    finally:
        lock.release()


def cmd_plan(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    if campaign.exists() and not args.profile_given:
        settings, jobs = campaign.settings(), campaign.jobs()
    else:
        settings = build_settings(campaign.name, args.profile, settings_overrides(args))
        tmp = RUNS_DIR / f"_plan-{campaign.name}"
        cohorts = resolve_cohorts(settings, tmp)
        jobs = build_jobs(settings, campaign.dir, cohorts)
        shutil.rmtree(tmp, ignore_errors=True)
    workers = int(args.workers) if str(args.workers) != "auto" else sysinfo.default_workers()
    states = campaign.states() if campaign.exists() else {}
    spu = seconds_per_unit(jobs, states)
    print(f"Campaign '{campaign.name}', profile {settings.profile}: {len(jobs)} jobs, seeds {settings.seeds}")
    by_group: Dict[str, List[Job]] = {}
    for job in jobs:
        by_group.setdefault(job.group, []).append(job)
    for group, group_jobs in by_group.items():
        cpu = sum(j.cost for j in group_jobs) * spu
        print(f"  {group:<11} {len(group_jobs):>4} jobs  ~{hours(cpu)} of single-core time")
    total = sum(j.cost for j in jobs) * spu
    print(f"Total ~{hours(total)} single-core; with {workers} workers about {hours(eta_seconds(jobs, states, workers, {}))}")
    print(f"(speed assumed: {1 / spu:,.0f} env steps/s per job; `python -m vm.runner bench` measures this machine)")
    if args.verbose:
        for job in order_jobs(jobs, args.order):
            print(f"    {job.id:<24} cost {job.cost:>14,.0f}  {' '.join(job.argv)}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    if not campaign.exists():
        raise SystemExit(f"No campaign '{campaign.name}' under {RUNS_DIR}.")
    jobs, states = campaign.jobs(), campaign.states()
    lock = _read_json(campaign.dir / ".lock") or {}
    running = {jid for jid, st in states.items() if st.get("status") == "running"}
    workers = int(args.workers) if str(args.workers) != "auto" else sysinfo.default_workers()
    fake_running = {
        jid: Running(next(j for j in jobs if j.id == jid), None, None, _parse_time(states[jid].get("started")), states[jid].get("started", "?"), 0)  # type: ignore[arg-type]
        for jid in running
        if any(j.id == jid for j in jobs)
    }
    print(status_text(campaign, jobs, states, workers, fake_running, None))
    if lock:
        alive = _pid_alive(int(lock.get("pid", -1))) if lock.get("host") == sysinfo.host_info()["hostname"] else None
        print(f"Runner: pid {lock.get('pid')} on {lock.get('host')} since {lock.get('started')}" + ("" if alive is None else (" (alive)" if alive else " (not running)")))
    else:
        print("Runner: not running.")
    return 0


def _parse_time(text: Optional[str]) -> float:
    try:
        return datetime.fromisoformat(str(text)).timestamp()
    except Exception:
        return time.time()


def cmd_collect(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    if not campaign.exists():
        raise SystemExit(f"No campaign '{campaign.name}' under {RUNS_DIR}.")
    written = refresh_tables(campaign, campaign.jobs(), campaign.states(), compile_pdf=args.pdf)
    print(f"Wrote {len(written)} LaTeX files to {campaign.dir / 'tex'}")
    if args.pdf:
        pdf = campaign.dir / "tex" / "preview.pdf"
        print(f"Preview: {pdf}" if pdf.is_file() else "pdflatex not found or failed: no preview.pdf")
    return 0


def cmd_save(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    save_dir = sysinfo.resolve_save_dir(args.save_dir)
    if save_dir is None:
        raise SystemExit("--save-dir is required (or 'auto' for OneDrive).")
    result = mirror(campaign.dir, save_dir / campaign.name, log=print)
    print(f"Copied {result['copied']} files to {save_dir / campaign.name} ({result['failed']} failed)")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    save_dir = sysinfo.resolve_save_dir(args.save_dir)
    if save_dir is None:
        raise SystemExit("--save-dir is required (or 'auto' for OneDrive).")
    n = restore(save_dir / campaign.name, campaign.dir)
    print(f"Restored {n} files into {campaign.dir}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    campaign = Campaign(args.campaign)
    name = "STOP_NOW" if args.now else "STOP"
    (campaign.dir / name).write_text(now(), encoding="utf-8")
    print(
        "Asked the runner to stop now; running jobs are stopped and rerun next time."
        if args.now
        else "Asked the runner to start no new job; it exits when the running jobs finish."
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    info = sysinfo.host_info()
    ok = True
    print(f"Host      {info['hostname']}  ({info['platform']})")
    print(f"Python    {info['python']}  ({sys.executable})")
    for module in ("torch", "stable_baselines3", "gymnasium", "numpy", "pandas", "sklearn"):
        print(f"{module:<9} {info[module]}")
        ok &= not str(info[module]).startswith("missing")
    print(f"CPUs      {info['cpus']['physical']} physical / {info['cpus']['logical']} logical -> default workers {sysinfo.default_workers()}")
    mem = info["memory_gb"]
    if mem["total"]:
        print(f"Memory    {mem['total']:.1f} GB total, {mem['available']:.1f} GB free (about 1.5 GB per job)")
    data = REPO_ROOT / "pfe-dataset-main" / "iot_dataset_clean.csv"
    print(f"Dataset   {'found' if data.is_file() else 'MISSING'}: {data}")
    ok &= data.is_file()
    roots = sysinfo.onedrive_roots()
    print("OneDrive  " + (", ".join(str(r) for r in roots) if roots else "not found (use --save-dir <folder>)"))
    try:
        target = sysinfo.resolve_save_dir(args.save_dir or "auto")
    except SystemExit as exc:
        ok = False
        target = None
        print(f"Save dir  {exc}")
    if target is not None:
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            print(f"Save dir  {target} (writable; results are copied here)")
        except Exception as exc:
            ok = False
            print(f"Save dir  {target} NOT writable: {exc}")
    print(f"git       {'available' if sysinfo.git_available() else 'not installed (only needed for --git)'}")
    if sysinfo.IS_WINDOWS:
        lp = sysinfo.long_paths_enabled()
        print(f"LongPaths {'enabled' if lp else 'disabled (fine unless the repository path is very deep)'}")
    print("OK" if ok else "PROBLEMS FOUND (see above)")
    return 0 if ok else 1


def cmd_bench(args: argparse.Namespace) -> int:
    result = sysinfo.bench(steps=args.steps)
    result.update({"host": sysinfo.host_info()["hostname"], "measured": now()})
    _write_json(RUNS_DIR / "bench.json", result)
    print(f"{result['steps_per_second']:,.0f} env steps/s per job (local DQN, one thread); saved to vm_runs/bench.json")
    return 0


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m vm.runner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def campaign_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--campaign", default="revision", help="Folder name under vm_runs/ (default: revision).")

    def plan_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--profile", default=None, choices=sorted(PROFILES), help="revision (paper), pilot (1 seed, 1/10 budget) or smoke (minutes).")
        sp.add_argument("--seeds", type=int, nargs="+", default=None)
        sp.add_argument("--rounds", type=int, default=None)
        sp.add_argument("--local-steps", type=int, default=None)
        sp.add_argument("--central-steps", type=int, default=None)
        sp.add_argument("--eval-episodes", type=int, default=None)
        sp.add_argument("--max-steps-episode", type=int, default=None)
        sp.add_argument("--groups", nargs="+", default=None, choices=list(GROUPS))
        sp.add_argument("--mus", type=float, nargs="+", default=None)
        sp.add_argument("--workers", default="auto", help="Jobs at once (default: physical cores - 1).")
        sp.add_argument("--order", default="seed-first", choices=["seed-first", "longest-first"])

    sp = sub.add_parser("run", help="Run or continue a campaign.")
    campaign_arg(sp)
    plan_args(sp)
    sp.add_argument("--save-dir", default="auto", help="Copy target: 'auto' (OneDrive), a folder, or 'none'.")
    sp.add_argument("--save-every", type=float, default=10.0, help="Minutes between periodic saves (default 10).")
    sp.add_argument("--git", action="store_true", help="Also commit the campaign folder to git after each save.")
    sp.add_argument("--git-push", action="store_true", help="Commit and push (implies --git).")
    sp.add_argument("--git-remote", default="origin")
    sp.add_argument("--git-branch", default=None, help="Push to this branch (default: current).")
    sp.add_argument("--threads", type=int, default=1, help="Math threads per job (default 1).")
    sp.add_argument("--max-attempts", type=int, default=2)
    sp.add_argument("--retry-failed", action="store_true")
    sp.add_argument("--mem-reserve-gb", type=float, default=1.5)
    sp.add_argument("--keep-originals", action="store_true", help="Copy job outputs instead of moving them out of reports/.")
    sp.add_argument("--pdf", action="store_true", help="Also compile tex/preview.pdf at each save (needs pdflatex).")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("plan", help="List the jobs and estimate the time.")
    campaign_arg(sp)
    plan_args(sp)
    sp.add_argument("-v", "--verbose", action="store_true")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("status", help="Progress of a campaign.")
    campaign_arg(sp)
    sp.add_argument("--workers", default="auto")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("collect", help="Rebuild results.json and the LaTeX files now.")
    campaign_arg(sp)
    sp.add_argument("--pdf", action="store_true", help="Compile tex/preview.pdf (needs pdflatex).")
    sp.set_defaults(func=cmd_collect)

    for name, func, text in (("save", cmd_save, "Copy the campaign folder to the save location now."), ("restore", cmd_restore, "Copy a saved campaign back (only missing files).")):
        sp = sub.add_parser(name, help=text)
        campaign_arg(sp)
        sp.add_argument("--save-dir", default="auto")
        sp.set_defaults(func=func)

    sp = sub.add_parser("stop", help="Stop a running campaign.")
    campaign_arg(sp)
    sp.add_argument("--now", action="store_true", help="Stop running jobs too (they rerun next time).")
    sp.set_defaults(func=cmd_stop)

    sp = sub.add_parser("doctor", help="Check Python packages, data, cores, memory, OneDrive.")
    sp.add_argument("--save-dir", default=None)
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("bench", help="Measure training speed on this machine.")
    sp.add_argument("--steps", type=int, default=3000)
    sp.set_defaults(func=cmd_bench)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "profile"):
        args.profile_given = args.profile is not None
        if args.profile is None:
            args.profile = "revision"
    if getattr(args, "git_push", False):
        args.git = True
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
