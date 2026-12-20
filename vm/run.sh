#!/usr/bin/env bash
# Start or continue a campaign on Linux/macOS, detached (survives logout).
#   bash vm/run.sh <campaign> [profile] [--foreground] [extra runner flags...]
#   bash vm/run.sh smoke smoke --foreground
#   SAVE_DIR=/mnt/onedrive bash vm/run.sh revision revision
#   bash vm/run.sh revision            # continue
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
CAMPAIGN="${1:-revision}"; shift || true
PROFILE_ARGS=()
if [ "${1:-}" != "" ] && [[ "${1}" != --* ]]; then PROFILE_ARGS=(--profile "$1"); shift; fi
FOREGROUND=0
EXTRA=()
for a in "$@"; do
  if [ "$a" = "--foreground" ]; then FOREGROUND=1; else EXTRA+=("$a"); fi
done
# ${a[@]+"${a[@]}"} expands an empty array under set -u on old bash (macOS).
ARGS=(-m vm.runner run --campaign "$CAMPAIGN" --save-dir "${SAVE_DIR:-auto}" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"})
if [ "$FOREGROUND" = 1 ]; then exec .venv/bin/python "${ARGS[@]}"; fi
mkdir -p "vm_runs/$CAMPAIGN"
nohup .venv/bin/python "${ARGS[@]}" > "vm_runs/$CAMPAIGN/console.out.txt" 2>&1 &
echo "Runner started (pid $!). Progress: vm_runs/$CAMPAIGN/STATUS.md"
