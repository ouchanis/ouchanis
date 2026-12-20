#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run Phase 1 experiments (bash version for Kaggle/Colab).

Usage:
  ./run_phase1.sh [--quick] [--with-rf] [--algos DQN,PPO,A2C] [--tag phase1]

Examples:
  ./run_phase1.sh --quick
  ./run_phase1.sh --with-rf
  ./run_phase1.sh --algos DQN --tag phase1_dqn_only
EOF
}

QUICK=0
WITH_RF=0
ALGOS="DQN,PPO,A2C"
TAG="phase1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      QUICK=1
      shift
      ;;
    --with-rf)
      WITH_RF=1
      shift
      ;;
    --algos)
      ALGOS="${2:-}"
      shift 2
      ;;
    --tag)
      TAG="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      usage
      exit 2
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

TIMESTEPS=25000
METRICS_EPISODES=20
EVAL_FREQ=10000

if [[ "$QUICK" -eq 1 ]]; then
  TIMESTEPS=5000
  METRICS_EPISODES=10
  EVAL_FREQ=2000
fi

echo ""
echo "==> Repo root: $ROOT_DIR"
echo "==> DRL sweep: timesteps=$TIMESTEPS algos=$ALGOS metrics_eval_episodes=$METRICS_EPISODES tag=$TAG"

python federated/scripts/run_drl_sweep.py \
  --timesteps "$TIMESTEPS" \
  --algos "$ALGOS" \
  --metrics-eval-episodes "$METRICS_EPISODES" \
  --eval-freq "$EVAL_FREQ" \
  --tag "$TAG"

echo ""
echo "==> Summarize DRL reports -> federated/reports/phase1_drl_summary.json"
python federated/scripts/summarize_drl_reports.py \
  --glob "drl_gateway_after_hfl_sweep_*.json" \
  --out "phase1_drl_summary.json"

if [[ "$WITH_RF" -eq 1 ]]; then
  echo ""
  echo "==> Centralized RandomForest baseline (aligned device split)"
  python federated/scripts/run_rf_baseline.py \
    --mode realistic \
    --max-clients 8 \
    --min-flows 300 \
    --tag "$TAG"
fi

echo ""
echo "==> Done. Outputs are in federated/reports/"
echo " - DRL raw reports: federated/reports/drl_gateway_after_hfl_sweep_*.json"
echo " - DRL summary:     federated/reports/phase1_drl_summary.json"
if [[ "$WITH_RF" -eq 1 ]]; then
  echo " - RF baseline:     federated/reports/rf_baseline_*.json"
fi

