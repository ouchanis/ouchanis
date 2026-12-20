#!/usr/bin/env bash
# One-time setup on a Linux or macOS machine: .venv, pinned packages, checks, tests.
#   bash vm/setup.sh            # CPU PyTorch (enough for these runs)
#   PYTHON=python3.12 bash vm/setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version; print("Using Python", sys.version.split()[0])'
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r vm/requirements-vm.txt
.venv/bin/python -m vm.runner doctor --save-dir "${SAVE_DIR:-auto}" || echo "doctor: see above"
PYTHONPATH="$REPO" .venv/bin/python -m unittest discover -s federated/tests -p "test_*.py"
.venv/bin/python -m vm.runner bench
echo "Next: bash vm/run.sh smoke smoke --foreground"
