"""Render the consolidated best-of-each-approach 6-row table as PNG + PDF.

Picks the **best published number per approach** from the three sources
this thesis has produced so far:

- ``THESIS_RESULTS.md`` (legacy phases 1-4 — centralized RF / DQN / LSTM,
  HFL MLP/LSTM/GRU on the realistic 8-client cohort).
- ``improve/results`` branch — Phase-4 sequence calibration with
  personalized head, capped pos_weight, and profile clustering (best
  supervised HFL row).
- ``reports/baselines/all_approaches_summary.json`` — Phase-5 baseline
  matrix on the realistic_balanced 5-client cohort (best DRL+FL row).

Outputs::

    reports/figures/best_results_table.png
    reports/figures/best_results_table.pdf

Run::

    python federated/scripts/make_best_results_table.py
    python federated/scripts/make_best_results_table.py --output-dir custom/path
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"


# Best-published numbers per approach. "—" rendered for unreported metrics.
# Header order is the slide-deck order the thesis uses.
HEADERS: Tuple[str, ...] = (
    "#",
    "Approach",
    "Cohort",
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "Weighted F1",
    "Micro F1",
    "FPR",
    "MCC",
    "Source",
)

ROWS: List[Tuple[str, ...]] = [
    (
        "1",
        "Centralized RF",
        "full TON-IoT",
        "0.9954",
        "0.9971",
        "0.9968",
        "0.9914",
        "0.9969",
        "—",
        "—",
        "0.0086",
        "—",
        "Phase 1 (RF)",
    ),
    (
        "2",
        "Centralized DRL (DQN)",
        "full TON-IoT, 1 M steps",
        "0.9058",
        "0.8645",
        "0.9355",
        "0.8819",
        "0.8986",
        "—",
        "—",
        "0.1181",
        "—",
        "Phase 1 (DRL)",
    ),
    (
        "3",
        "Local-only DRL (DQN)",
        "realistic_balanced 5-client",
        "0.9981",
        "1.0000",
        "0.9971",
        "1.0000",
        "—",
        "0.7902",
        "0.9986",
        "0.0000",
        "0.9959",
        "Phase 5 baseline",
    ),
    (
        "4",
        "FedAvg + DRL (DQN)",
        "realistic_balanced 5-client",
        "0.5991",
        "0.6000",
        "0.9985",
        "0.0000",
        "—",
        "0.5995",
        "0.7493",
        "1.0000",
        "−0.0245",
        "Phase 5 baseline",
    ),
    (
        "5",
        "Standard HFL (GRU, no DRL)",
        "realistic 8-client, seq=10",
        "—",
        "—",
        "—",
        "—",
        "0.8689",
        "0.9654",
        "—",
        "—",
        "—",
        "improve/results, Phase 4",
    ),
    (
        "6",
        "HFL + DRL (DQN, all 3 fixes)",
        "realistic_balanced 5-client",
        "0.9809",
        "0.9719",
        "0.9975",
        "0.9549",
        "—",
        "0.6092",
        "0.9845",
        "0.0451",
        "0.9601",
        "Phase 5 main approach",
    ),
]


def _style_cell(cell, *, header: bool = False) -> None:
    cell.set_edgecolor("#000000")
    cell.set_linewidth(0.8)
    if header:
        cell.set_facecolor("#e5e7eb")
        cell.get_text().set_fontweight("bold")
        cell.get_text().set_color("#000000")
    else:
        cell.set_facecolor("#ffffff")
        cell.get_text().set_color("#000000")


def _render(out_dir: Path, dpi: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    n_rows = len(ROWS)
    n_cols = len(HEADERS)

    # Plain wide aspect — readable in a screenshot at typical screen widths.
    fig_w = 18.0
    fig_h = 0.55 * (n_rows + 1) + 0.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    table_rows = [list(r) for r in ROWS]
    table = ax.table(
        cellText=table_rows,
        colLabels=list(HEADERS),
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.6)

    # Column-by-column width hinting.
    col_widths = {
        "#": 0.025,
        "Approach": 0.16,
        "Cohort": 0.16,
        "Accuracy": 0.06,
        "Precision": 0.06,
        "Recall": 0.06,
        "Specificity": 0.07,
        "F1": 0.05,
        "Weighted F1": 0.07,
        "Micro F1": 0.06,
        "FPR": 0.05,
        "MCC": 0.06,
        "Source": 0.16,
    }
    total = sum(col_widths.values())
    for col_idx, header in enumerate(HEADERS):
        rel = col_widths[header] / total
        for row_idx in range(n_rows + 1):
            cell = table[(row_idx, col_idx)]
            cell.set_width(rel)

    # Header row.
    for col_idx in range(n_cols):
        _style_cell(table[(0, col_idx)], header=True)

    # Data rows.
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            _style_cell(table[(row_idx + 1, col_idx)])

    # Left-align text columns.
    for row_idx in range(n_rows + 1):
        for col_idx, hdr in enumerate(HEADERS):
            cell = table[(row_idx, col_idx)]
            if hdr in {"Approach", "Cohort", "Source"}:
                cell.get_text().set_horizontalalignment("left")
                cell.PAD = 0.04
            else:
                cell.get_text().set_horizontalalignment("center")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    png_path = out_dir / "best_results_table.png"
    pdf_path = out_dir / "best_results_table.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def main() -> int:
    p = argparse.ArgumentParser(
        description="Render the 6-row best-results table as PNG + PDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--dpi", type=int, default=220)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    paths = _render(out_dir, dpi=int(args.dpi))
    for path in paths:
        try:
            rel = path.relative_to(PROJECT_ROOT)
        except ValueError:
            rel = path
        print(f"[best_results_table] wrote {rel}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
