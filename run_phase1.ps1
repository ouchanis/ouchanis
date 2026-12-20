param(
  # Quick mode uses fewer timesteps; good for sanity checks.
  [switch]$Quick,

  # Run the centralized RandomForest baseline too.
  [switch]$WithRF,

  # Algorithms to run (comma-separated): DQN,PPO,A2C
  [string]$Algos = "DQN,PPO,A2C",

  # Optional tag appended to report suffixes/filenames.
  [string]$Tag = "phase1"
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$msg) {
  Write-Host ""
  Write-Host "==> $msg"
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Step "Repo root: $RepoRoot"

# Timesteps: quick for pipeline validation, otherwise "real" sweep scale.
$timesteps = 25000
$metricsEpisodes = 20
$evalFreq = 10000

if ($Quick) {
  $timesteps = 5000
  $metricsEpisodes = 10
  $evalFreq = 2000
}

Write-Step "Phase 1 DRL sweep (timesteps=$timesteps, algos=$Algos, metrics_eval_episodes=$metricsEpisodes, tag=$Tag)"
python federated/scripts/run_drl_sweep.py `
  --timesteps $timesteps `
  --algos $Algos `
  --metrics-eval-episodes $metricsEpisodes `
  --eval-freq $evalFreq `
  --tag $Tag

Write-Step "Summarize DRL reports to federated/reports/phase1_drl_summary.json"
python federated/scripts/summarize_drl_reports.py `
  --glob "drl_gateway_after_hfl_sweep_*.json" `
  --out "phase1_drl_summary.json"

if ($WithRF) {
  Write-Step "Run centralized RandomForest baseline (aligned device split)"
  python federated/scripts/run_rf_baseline.py `
    --mode realistic `
    --max-clients 8 `
    --min-flows 300 `
    --tag $Tag
}

Write-Step "Done. Outputs are in federated/reports/"
Write-Host " - DRL raw reports: federated/reports/drl_gateway_after_hfl_sweep_*.json"
Write-Host " - DRL summary:     federated/reports/phase1_drl_summary.json"
if ($WithRF) {
  Write-Host " - RF baseline:     federated/reports/rf_baseline_*.json"
}

