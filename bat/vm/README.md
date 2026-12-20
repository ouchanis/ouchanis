# Running the revision experiments on a VM

`vm/` runs the full revision schedule unattended on one machine (Windows
first; Linux and macOS work too) and turns the results into LaTeX you can
`\input` into the paper.

- **Parallel.** The schedule is split into 130 independent jobs (one
  experiment cell and one seed each). Several run at once, one math thread
  each.
- **Saved automatically.** After every finished job and every 10 minutes the
  campaign folder is copied to the VM's OneDrive Desktop:
  `C:\Users\1933358\OneDrive - Cesi\Bureau\Malware-Detection-FL-DRL-IoT-DT-results\<campaign>\`.
  OneDrive syncs it, so `STATUS.md` there shows the progress from any device.
- **Resumable.** Stopped, crashed or rebooted: run the same command again
  and finished jobs are skipped. On another machine the runner first
  restores the campaign from OneDrive, then continues.
- **LaTeX output.** Each save rebuilds `tex/`: tables (`tab_*.tex`,
  booktabs `tabular`), TikZ/pgfplots figures (`fig_*.tex`, data inline) and
  `results_macros.tex` with every number quoted in the text.

## 1. Set up (once)

1. Install Python 3.12 from python.org (tick *Add python.exe to PATH*).
   Git is optional.
2. Put the repository **outside OneDrive**, for example `C:\work\malware-fl`.
   The `.venv` folder holds thousands of files that OneDrive would try to
   sync. Only the results go to OneDrive.
3. Make sure OneDrive is signed in and running on the VM. Results go to
   `C:\Users\1933358\OneDrive - Cesi\Bureau\Malware-Detection-FL-DRL-IoT-DT-results`
   (`--save-dir auto`, the default). Elsewhere, `auto` uses `Bureau` or
   `Desktop` inside the OneDrive folder it finds; `-SaveDir <folder>` picks
   any other folder.
4. In PowerShell, from the repository folder:

   ```powershell
   powershell -ExecutionPolicy Bypass -File vm\setup.ps1
   ```

   This creates `.venv`, installs `vm\requirements-vm.txt`, checks Python,
   data, cores, memory and the OneDrive folder (`doctor`), runs the unit
   tests, and measures the training speed of the machine (`bench`).

### With Anaconda: double-click the batch files

With the repository in `C:\MD` and Anaconda installed, the numbered files in
the repository folder do everything; no PowerShell needed.

| File | What it does |
|---|---|
| `1_setup.bat` | once: conda env `malwarefl` (Python 3.12, conda-forge), packages, checks, tests, speed |
| `2_smoke_test.bat` | every job on a tiny budget, about 5 minutes |
| `3_run_revision.bat` | starts or continues the paper schedule in a minimized window |
| `4_status.bat` | progress, failures, time left |
| `5_stop.bat` / `6_stop_now.bat` | stop after the running jobs / stop now |
| `7_autostart_on.bat` / `8_autostart_off.bat` | continue automatically after each logon (Startup folder, no admin rights) |

They find Anaconda in the usual places; if yours is elsewhere, set
`CONDA_ROOT` at the top of `vm\conda_env.bat`.

## 2. Check the pipeline (about 5 minutes)

```powershell
powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign smoke -Schedule smoke -Foreground
```

Every job runs once on a tiny budget. The numbers are meaningless; what
matters is that all 23 jobs finish and that `vm_runs\smoke\tex\` and the
OneDrive copy appear.

## 3. Run the paper schedule

```powershell
powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign revision -Schedule revision
powershell -ExecutionPolicy Bypass -File vm\autostart.ps1 -Campaign revision
```

The first line starts the runner in the background (it keeps running when
you disconnect from the VM; signing out stops it). The second resumes the
campaign automatically at each logon, for example after a Windows Update
reboot. The runner also keeps Windows from sleeping while jobs run.

`-Schedule pilot` runs one seed at a tenth of the budget: a first look at
every table in a few hours. Use another `-Campaign` name for it; a campaign
refuses to mix budgets.

## 4. Follow, stop, continue

| Action | Command |
|---|---|
| Progress | `vm\status.ps1 -Campaign revision`, or open `STATUS.md` in OneDrive |
| Stop after the running jobs | `vm\stop.ps1 -Campaign revision` |
| Stop now (running jobs rerun later) | `vm\stop.ps1 -Campaign revision -Now` |
| Continue | `vm\run.ps1 -Campaign revision` |
| Rerun failed jobs | `vm\run.ps1 -Campaign revision -Extra "--retry-failed"` |
| Rebuild tables now | `.venv\Scripts\python -m vm.runner collect --campaign revision --pdf` |
| Move to another machine | set up there, then `vm\run.ps1 -Campaign revision` |

A failed job is retried once; after that it is listed in `STATUS.md` with
the end of its log (`logs\<job>.log`).

On Linux: `bash vm/setup.sh`, then `bash vm/run.sh revision revision`
(`SAVE_DIR=<folder>` to save elsewhere than `~/OneDrive*`).

## 5. Use the results in the paper

Copy `vm_runs\revision\tex\` into the paper folder (say as `results\`) and
add to the preamble:

```latex
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{fillbetween,groupplots}
\input{results/results_macros}
```

Then, inside the existing floats:

```latex
\begin{table}[t]\centering
\caption{...}\label{tab:fed-drl-matrix}
\input{results/tab_fed_drl_rb5}
\end{table}

\begin{figure}[t]\centering
\input{results/fig_roundwise_r8}
\caption{...}\label{fig:roundwise}
\end{figure}

... pooled specificity falls to \RSval{r8.round.spec.final.pm} ...
```

A cell reads `mean ± half-width of the 95% Student-t interval over seeds`.
A cell built from fewer seeds than planned carries a small `(n/N)` mark.
An unknown macro key prints **??** instead of breaking the build;
`tex\results_macros.csv` lists every key.

| Generated file | Paper element | Jobs |
|---|---|---|
| `tab_config.tex` | Table 4 values, $r_\varnothing$ of Table 3 | settings + code |
| `tab_centralized_drl.tex` | Table 8 (with deferral, post-guard share) | `cnb-*` |
| `tab_supervised_regimes.tex` | Table 10 | `sup-mlp-*` |
| `tab_sequence_models.tex` | Table 11 | `sup-lstm/gru/gru-imp` |
| `tab_fed_drl_r8.tex` | Table 12 | `kap-l0-*` |
| `tab_fed_drl_rb5.tex` | Table 13 (incl. fog-pooled row) | `ra-local/pa/hfldrl`, `fog` |
| `tab_rb5_matrix.tex` | all RB5 approaches, Table 14 inputs | `ra-*`, `fog` |
| `tab_perclient_rb5.tex` | Table D3 (Appendix D) | `ra-pa`, `ra-hfldrl` |
| `fig_roundwise_r8.tex` | Fig. 7, round-wise collapse | `kap-l0-plain` |
| `fig_statedep_r8.tex` | Fig. 8, state dependence | `kap-l0-plain` |
| `tab_kappa_sweep.tex`, `fig_skew.tex` | Fig. 9, skew sweep | `kap-*` |
| `tab_fedprox_drl.tex`, `fig_fedprox_drl.tex` | Fig. 10, proximal term on DRL | `prox-*`, `ra-pa` (μ = 0) |
| `tab_fog_controls.tex` | fog-pooled reference paragraph | `fog` |
| `fig_*_rb5.tex` | same diagnostics on RB5 (extra) | `ra-pa` |

`tex\preview.tex` puts all of them in one document; `--pdf` compiles it.

## 6. Time and resources

Measured: about 490 environment steps per second per job (local DQN, one
thread). The revision schedule is about 440 single-core hours; the kappa
sweep alone is over half of it.

| Workers | Wall-clock (estimate) |
|---:|---:|
| 4 | 4.5 days |
| 8 | 2.3 days |
| 16 | 27 h |
| 32 | 14 h |

`python -m vm.runner plan --campaign revision --profile revision --workers N`
prints the estimate for N workers; after the first jobs finish,
`STATUS.md` uses the measured speed. By default the runner uses one worker
per physical core minus one. Each job needs about 1.3 GB of memory; the
runner waits for free memory before starting another job. The finished
campaign takes roughly 0.5-1 GB in OneDrive (reports, logs, 15 small model
files).

## 7. Where things are

```
vm_runs/<campaign>/
  STATUS.md          progress, time left, failures
  campaign.json      settings, cohorts, package versions, code commit
  jobs.json          the job list
  state/<job>.json   status, attempts, time, memory, output files
  logs/<job>.log     everything the job printed
  outputs/<job>/     the job's report files (moved out of reports/)
  summary/results.json  aggregated means and intervals
  tex/               LaTeX tables, figures, macros, preview
```

`--git` (or `-Git` on `run.ps1`) also commits this folder after each
finished job; `--git-push` pushes too.

## 8. Changes to the existing code

- `federated/drl_gateway/evaluate.py`: the personalization fine-tune called
  SB3 with `progress_bar=True` unconditionally. Without the `rich` package
  this raised `ImportError`, so HFL + DRL (the main approach) failed on a
  fresh install. It now follows `FL_DRL_PROGRESS_BAR` and turns the bar off
  when `tqdm` or `rich` is missing; `train.py`, `local_drl_fedavg.py` and
  `run_centralized_drl.py` use the same switch (`federated/runtime.py`).
- `requirements.txt`: stable-baselines3, gymnasium, tqdm and rich were
  commented out although every DRL script imports them.
- `federated/orchestration/hfl_simulation.py`: the training-loop report name
  did not encode the fog count or the kappa level. The three levels of the
  kappa sweep wrote one file name, so each level overwrote the previous one
  and the sweep rows pointed at the last file. Names now get `_nf<F>` (more
  than one fog) and `_kc<n>` (n clients collapsed); names of single-fog,
  uncollapsed runs are unchanged. `FL_REPORT_TAG` adds a per-job suffix so
  parallel jobs never share a file.
- `run_kappa_sweep.py`: `--levels` and `--arms` run one cell per process.
- `test_hfl_availability.py`: the integration tests overwrote two tracked
  files in `federated/reports/`; they now write to a temporary folder.
