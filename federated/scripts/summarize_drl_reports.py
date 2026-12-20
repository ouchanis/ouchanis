"""
Summarize DRL gateway reports into one JSON (for quick thesis tables/plots later).

Run from repository root:

    python federated/scripts/summarize_drl_reports.py
    python federated/scripts/summarize_drl_reports.py --glob "drl_gateway_after_hfl_sweep_*.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

# Ensure repo root is importable even if executed from elsewhere.
# File: <repo>/federated/scripts/summarize_drl_reports.py -> parents[2] == <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from federated.drl_gateway.env import GatewayRewardConfig
from federated.paths import REPORTS_FL


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate DRL JSON reports under federated/reports/")
    p.add_argument(
        "--glob",
        type=str,
        default="drl_gateway_after_hfl_*.json",
        help="Glob pattern under federated/reports (default: drl_gateway_after_hfl_*.json)",
    )
    p.add_argument(
        "--out",
        type=str,
        default="drl_report_summary.json",
        help="Output filename under federated/reports/",
    )
    args = p.parse_args()

    report_paths = sorted(REPORTS_FL.glob(str(args.glob)))
    rows: List[Dict[str, Any]] = []

    for rp in report_paths:
        try:
            obj = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue

        rc = obj.get("reward_config") or {}
        # Normalize to the dataclass fields when possible.
        rc_norm = {
            "correct_reward": rc.get("correct_reward", 1.0),
            "false_positive_penalty": rc.get("false_positive_penalty", 2.0),
            "false_negative_penalty": rc.get("false_negative_penalty", 2.0),
            "observe_cost": rc.get("observe_cost", 0.1),
        }
        cfg = GatewayRewardConfig(**{k: float(v) for k, v in rc_norm.items()})

        for fr in obj.get("fog_results", []) or []:
            metrics = (fr or {}).get("val_classification_metrics") or {}
            if not metrics:
                continue
            rows.append(
                {
                    "report": str(rp.name),
                    "report_suffix": obj.get("report_suffix"),
                    "algo": fr.get("algo"),
                    "fog_id": fr.get("fog_id"),
                    "n_clients": fr.get("n_clients"),
                    "reward_config": asdict(cfg),
                    "precision": _safe_float(metrics.get("precision")),
                    "recall": _safe_float(metrics.get("recall")),
                    "f1": _safe_float(metrics.get("f1")),
                    "fpr": _safe_float(metrics.get("fpr")),
                    "mean_observe_before_decision": _safe_float(
                        metrics.get("mean_observe_before_decision")
                    ),
                    "n_decisions": _safe_float(metrics.get("n_decisions")),
                }
            )

    out = {
        "n_reports": len(report_paths),
        "n_rows": len(rows),
        "rows": rows,
    }

    REPORTS_FL.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_FL / str(args.out)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} with {len(rows)} rows")


if __name__ == "__main__":
    main()

