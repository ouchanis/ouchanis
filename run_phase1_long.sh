#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run one long Phase-1 DRL job (bash version for Kaggle/Colab).

Usage:
  ./run_phase1_long.sh [--algo PPO] [--timesteps 1000000] [--fp 4] [--fn 1] [--obs 0.1] [--tag phase1_final]

Notes:
  - This runs ONE algo (default PPO) for long timesteps per fog.
  - It writes a unique JSON report under federated/reports/.
EOF
}

ALG="PPO"
TIMESTEPS="1000000"
FP="4"
FN="1"
OBS="0.1"
TAG="phase1_final"
N_FOGS="2"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --algo) ALG="${2:-}"; shift 2;;
    --timesteps) TIMESTEPS="${2:-}"; shift 2;;
    --fp) FP="${2:-}"; shift 2;;
    --fn) FN="${2:-}"; shift 2;;
    --obs) OBS="${2:-}"; shift 2;;
    --tag) TAG="${2:-}"; shift 2;;
    --n-fogs) N_FOGS="${2:-}"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo ""
echo "==> Repo root: $ROOT_DIR"
echo "==> Long run: algo=$ALG timesteps=$TIMESTEPS fp=$FP fn=$FN obs=$OBS tag=$TAG n_fogs=$N_FOGS"

python federated/scripts/run_drl_longrun.py \
  --algo "$ALG" \
  --timesteps "$TIMESTEPS" \
  --fp "$FP" \
  --fn "$FN" \
  --obs "$OBS" \
  --tag "$TAG" \
  --n-fogs "$N_FOGS"

echo ""
echo "==> Done. Check federated/reports/ for drl_gateway_after_hfl_long_*.json"

