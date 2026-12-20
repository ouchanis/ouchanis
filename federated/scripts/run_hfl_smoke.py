"""
Run from repository root (so `federated` imports resolve):

    python scripts/run_hfl_smoke.py
    python scripts/run_hfl_smoke.py --n-fogs 2

Or:

    python -m federated
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure repo root is importable even if executed from elsewhere.
# File: <repo>/federated/scripts/run_hfl_smoke.py -> parents[2] == <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from federated.orchestration.hfl_simulation import run_smoke_test


def main() -> None:
    p = argparse.ArgumentParser(description="HFL smoke test (partition + toy FedAvg + costs)")
    p.add_argument("--n-fogs", type=int, default=1, help="Number of fog aggregators (default: 1)")
    p.add_argument("--min-flows", type=int, default=300, help="Min rows per device to keep as client")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    result = run_smoke_test(min_flows=args.min_flows, n_fogs=args.n_fogs, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
