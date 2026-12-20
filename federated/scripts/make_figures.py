"""Generate thesis-ready figures from existing JSON reports.

This script reads the canonical artifacts already produced by the rest of the
pipeline and renders six publication-quality figures (PNG + PDF, ~200 DPI):

1. ``headline_comparison``        — F1 of RF / LSTM / DRL DQN / HFL FedAvg
2. ``drl_confusion_matrices``     — DQN / A2C / PPO confusion matrices
3. ``drl_action_distribution``    — DQN action histogram (Observe / Benign / Malicious)
4. ``hfl_modes_comparison``       — HFL FedAvg macro & weighted F1 across the
                                    controlled / semi-controlled / realistic modes
5. ``fedprox_mu_sweep``           — FedProx mu sweep with FedAvg baseline,
                                    mean ± std across seeds
6. ``iot_availability_comparison`` — Realistic FedAvg: full participation vs
                                    IoT-style partial participation per round

Inputs (resolved relative to the repository root)::

    reports/phase1/centralized_drl/drl_test_metrics.json
    federated/reports/training_loop_<mode>.json   (legacy)
    federated/reports/training_loop_<mode>_seed<SEED>_r<ROUNDS>.json   (current)
    federated/reports/training_loop_realistic_avail_iot_seed42_r<N>_k<K>.json   (optional — IoT; ``K`` = min active clients / round, default 3)
    reports/phase2/fedprox_sweep_summary.json     (optional — falls back to
                                                   hard-coded sweep numbers)

Outputs::

    reports/figures/<name>.png
    reports/figures/<name>.pdf

Usage
-----
::

    python federated/scripts/make_figures.py
    python federated/scripts/make_figures.py --output-dir my_figs
    python federated/scripts/make_figures.py --skip-fedprox  # don't try to plot
                                                              # the FedProx sweep

The script never fails the whole run because one input is missing; it prints
which figure was skipped and continues.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless-safe (Kaggle, CI, no display)
import matplotlib.pyplot as plt
import numpy as np

from federated.orchestration.iot_profiles import (
    IOT_DEFAULT_MIN_ACTIVE_CLIENTS,
    IOT_REALISTIC_DEFAULT_ROUNDS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"

# Hard-coded baseline metrics (pinned in reports/THESIS_RESULTS.md §1).
BASELINE_METRICS: Dict[str, Dict[str, float]] = {
    "Random Forest": {"acc": 0.995, "prec": 0.997, "rec": 0.996, "f1": 0.996},
    "LSTM":          {"acc": 0.976, "prec": 0.991, "rec": 0.887, "f1": 0.936},
}

# Fallback FedProx aggregated table — used only when the sweep JSON is absent
# (e.g. the user runs make_figures.py on a fresh checkout before re-running
# the sweep). Mean / std across the canonical 3-seed run on Kaggle T4.
FEDPROX_FALLBACK: List[Dict[str, Any]] = [
    {"aggregator": "fedavg",  "mu": 0.0,   "macro_f1_mean": 0.7557, "macro_f1_std": 0.0759},
    {"aggregator": "fedprox", "mu": 0.001, "macro_f1_mean": 0.6559, "macro_f1_std": 0.2147},
    {"aggregator": "fedprox", "mu": 0.01,  "macro_f1_mean": 0.5859, "macro_f1_std": 0.3138},
    {"aggregator": "fedprox", "mu": 0.1,   "macro_f1_mean": 0.5801, "macro_f1_std": 0.3222},
    {"aggregator": "fedprox", "mu": 1.0,   "macro_f1_mean": 0.5956, "macro_f1_std": 0.3008},
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Where to write figures. Default: {DEFAULT_OUTPUT_DIR}",
    )
    p.add_argument(
        "--skip-fedprox",
        action="store_true",
        help="Skip the FedProx mu sweep plot even if the JSON exists.",
    )
    p.add_argument(
        "--skip-iot-availability",
        action="store_true",
        help="Skip the IoT partial-participation comparison figure.",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="PNG output DPI (PDF is vector and ignores this).",
    )
    return p.parse_args()


def load_json_safe(path: Path) -> Optional[dict]:
    """Return parsed JSON or ``None`` if the file is missing / malformed."""
    if not path.is_file():
        print(f"  [skip] missing input: {path}", file=sys.stderr)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  [skip] cannot parse {path}: {exc}", file=sys.stderr)
        return None


def load_hfl_fedavg_mode_report(
    reports_dir: Path,
    mode: str,
    *,
    prefer_seed: int = 42,
) -> Optional[dict]:
    """Load FedAvg ``training_loop_<mode>`` JSON for HFL mode figures.

    Prefer the legacy filename ``training_loop_<mode>.json`` when present so
    older checkouts keep working. Otherwise choose the newest ``_r<rounds>``
    among files ``training_loop_<mode>_seed*_r*.json``, breaking ties by
    closeness of seed to ``prefer_seed`` (default 42, matching thesis tables).
    """
    legacy = reports_dir / f"training_loop_{mode}.json"
    doc = load_json_safe(legacy)
    if doc is not None:
        return doc

    rx = re.compile(rf"^training_loop_{re.escape(mode)}_seed(\d+)_r(\d+)\.json$")
    best_key: Optional[tuple[int, int]] = None
    best_path: Optional[Path] = None
    for path in reports_dir.glob(f"training_loop_{mode}_seed*_r*.json"):
        m = rx.match(path.name)
        if not m:
            continue
        seed, rounds = int(m.group(1)), int(m.group(2))
        key = (rounds, -abs(seed - prefer_seed))
        if best_key is None or key > best_key:
            best_key = key
            best_path = path
    if best_path is None:
        print(
            f"  [skip] no training_loop_{mode}.json or "
            f"training_loop_{mode}_seed*_r*.json under {reports_dir}",
            file=sys.stderr,
        )
        return None
    return load_json_safe(best_path)


def load_hfl_iot_realistic_report(
    reports_dir: Path,
    seed: int,
    preferred_rounds: int,
    preferred_min_active: int = IOT_DEFAULT_MIN_ACTIVE_CLIENTS,
) -> Optional[dict]:
    """Load IoT realistic JSON: prefer ``*_r{N}_k{K}``, then older names."""
    candidates = [
        reports_dir
        / f"training_loop_realistic_avail_iot_seed{seed}_r{preferred_rounds}_k{preferred_min_active}.json",
        reports_dir / f"training_loop_realistic_avail_iot_seed{seed}_r{preferred_rounds}.json",
        reports_dir / f"training_loop_realistic_avail_iot_seed{seed}.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"  [skip] cannot parse {path}: {exc}", file=sys.stderr)
            continue
    print(
        f"  [skip] missing IoT realistic report for seed={seed} "
        f"(tried *_r{preferred_rounds}_k{preferred_min_active}.json, *_r{preferred_rounds}.json, legacy)",
        file=sys.stderr,
    )
    return None


def save_fig(fig: plt.Figure, output_dir: Path, name: str, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{name}.png"
    pdf_path = output_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png_path.relative_to(PROJECT_ROOT)} (+ .pdf)")


def configure_style() -> None:
    """Lightweight, thesis-friendly matplotlib defaults — no extra packages."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.autolayout": True,
            "savefig.dpi": 200,
        }
    )


# --------------------------------------------------------------------------- #
# Figure 1 — headline comparison
# --------------------------------------------------------------------------- #


def fig_headline_comparison(
    drl_metrics: Optional[dict],
    hfl_realistic: Optional[dict],
    output_dir: Path,
    dpi: int,
) -> None:
    if not drl_metrics or not hfl_realistic:
        print("  [skip] headline_comparison: DRL or HFL realistic missing")
        return

    drl_dqn_f1 = float(drl_metrics["DQN"]["f1"])
    hfl_macro = float(hfl_realistic["final_global_test_summary"]["macro_test_f1"])
    hfl_weighted = float(
        hfl_realistic["final_global_test_summary"]["weighted_test_f1"]
    )

    labels = ["RF", "LSTM", "DRL (DQN)", "HFL macro", "HFL weighted"]
    values = [
        BASELINE_METRICS["Random Forest"]["f1"],
        BASELINE_METRICS["LSTM"]["f1"],
        drl_dqn_f1,
        hfl_macro,
        hfl_weighted,
    ]
    colors = ["#3a86ff", "#3a86ff", "#fb5607", "#8338ec", "#8338ec"]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.012,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("F1 score")
    ax.set_title(
        "TON-IoT detection F1: classical ML vs sequential DRL vs federated HFL",
        pad=22,
    )

    # Subtle group dividers
    ax.axvline(1.5, color="gray", linestyle=":", linewidth=0.7)
    ax.axvline(2.5, color="gray", linestyle=":", linewidth=0.7)
    ax.text(0.5, 1.10, "Centralized supervised", ha="center", fontsize=9, color="gray")
    ax.text(2.0, 1.10, "Centralized DRL", ha="center", fontsize=9, color="gray")
    ax.text(3.5, 1.10, "Federated supervised", ha="center", fontsize=9, color="gray")

    save_fig(fig, output_dir, "headline_comparison", dpi)


# --------------------------------------------------------------------------- #
# Figure 2 — DRL confusion matrices
# --------------------------------------------------------------------------- #


def _plot_confusion(ax: plt.Axes, cm: Dict[str, int], title: str) -> None:
    tn, fp = int(cm["tn"]), int(cm["fp"])
    fn, tp = int(cm["fn"]), int(cm["tp"])
    mat = np.array([[tn, fp], [fn, tp]], dtype=int)

    im = ax.imshow(mat, cmap="Blues", aspect="equal")
    for (i, j), v in np.ndenumerate(mat):
        # Pick text color by intensity threshold.
        intensity = mat[i, j] / max(mat.max(), 1)
        color = "white" if intensity > 0.5 else "black"
        ax.text(j, i, f"{v}", ha="center", va="center", color=color, fontsize=11)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred Benign", "Pred Malicious"], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["True Benign", "True Malicious"], fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(False)
    return im


def fig_drl_confusion_matrices(
    drl_metrics: Optional[dict], output_dir: Path, dpi: int
) -> None:
    if not drl_metrics:
        print("  [skip] drl_confusion_matrices: DRL metrics missing")
        return

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for ax, algo in zip(axes, ("DQN", "A2C", "PPO")):
        cm = drl_metrics.get(algo, {}).get("confusion_matrix")
        if cm is None:
            ax.set_visible(False)
            continue
        f1 = drl_metrics[algo].get("f1", float("nan"))
        _plot_confusion(ax, cm, f"{algo}  (F1 = {f1:.3f})")

    fig.suptitle("Centralized DRL — confusion matrices on TON-IoT test", y=1.02)
    save_fig(fig, output_dir, "drl_confusion_matrices", dpi)


# --------------------------------------------------------------------------- #
# Figure 3 — DRL action distribution (DQN)
# --------------------------------------------------------------------------- #


def fig_drl_action_distribution(
    drl_metrics: Optional[dict], output_dir: Path, dpi: int
) -> None:
    if not drl_metrics or "DQN" not in drl_metrics:
        print("  [skip] drl_action_distribution: DQN metrics missing")
        return

    ad = drl_metrics["DQN"].get("action_distribution", {})
    if not ad:
        print("  [skip] drl_action_distribution: empty action_distribution")
        return

    # action ids in our env: 0 = Benign, 1 = Malicious, 2 = Observe
    counts = {
        "Benign":    int(ad.get("0", 0)),
        "Malicious": int(ad.get("1", 0)),
        "Observe":   int(ad.get("2", 0)),
    }
    total = sum(counts.values()) or 1
    pcts = {k: 100.0 * v / total for k, v in counts.items()}

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    bars = ax.bar(
        counts.keys(),
        counts.values(),
        color=["#3a86ff", "#fb5607", "#8338ec"],
        edgecolor="black",
        linewidth=0.5,
    )
    for bar, (label, v) in zip(bars, counts.items()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + total * 0.01,
            f"{v}\n({pcts[label]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("Action count over 10k test steps")
    ax.set_title(
        "DQN action distribution — agent learns to use 'Observe' for evidence"
    )
    ax.set_ylim(0, max(counts.values()) * 1.18)
    save_fig(fig, output_dir, "drl_action_distribution", dpi)


# --------------------------------------------------------------------------- #
# Figure 4 — HFL mode comparison
# --------------------------------------------------------------------------- #


def fig_hfl_modes_comparison(
    hfl_controlled: Optional[dict],
    hfl_semi: Optional[dict],
    hfl_realistic: Optional[dict],
    output_dir: Path,
    dpi: int,
) -> None:
    triples = [
        ("Controlled (1 client)", hfl_controlled),
        ("Semi-controlled (2 clients)", hfl_semi),
        ("Realistic (8 clients)", hfl_realistic),
    ]
    if any(d is None for _, d in triples):
        print("  [skip] hfl_modes_comparison: one of the HFL reports is missing")
        return

    labels = [lbl for lbl, _ in triples]
    macro = [d["final_global_test_summary"]["macro_test_f1"] for _, d in triples]
    weighted = [
        d["final_global_test_summary"]["weighted_test_f1"] for _, d in triples
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    b1 = ax.bar(
        x - width / 2,
        macro,
        width,
        label="Macro F1",
        color="#3a86ff",
        edgecolor="black",
        linewidth=0.5,
    )
    b2 = ax.bar(
        x + width / 2,
        weighted,
        width,
        label="Weighted F1",
        color="#fb5607",
        edgecolor="black",
        linewidth=0.5,
    )

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1 score (global test set)")
    ax.set_title(
        "HFL FedAvg under three client-partition regimes (seed=42, 5 rounds)"
    )
    ax.legend(loc="lower left")
    save_fig(fig, output_dir, "hfl_modes_comparison", dpi)


# --------------------------------------------------------------------------- #
# Figure 5a — IoT client availability (partial participation)
# --------------------------------------------------------------------------- #


def fig_iot_availability_comparison(
    hfl_realistic: Optional[dict],
    iot_macro_stats: Optional[tuple[float, float]],
    iot_weighted_stats: Optional[tuple[float, float]],
    output_dir: Path,
    dpi: int,
) -> None:
    """``iot_*_stats`` are (mean, pstdev) over seeds; skip if None."""
    if not hfl_realistic or iot_macro_stats is None or iot_weighted_stats is None:
        print(
            "  [skip] iot_availability_comparison: "
            "need training_loop_realistic.json (or training_loop_realistic_seed*_r*.json) "
            "and at least one training_loop_realistic_avail_iot_seed*_r*.json (or legacy without _r)"
        )
        return

    labels = [
        "Realistic\n(all clients / round)",
        "Realistic +\nIoT availability (3 seeds)",
    ]
    macro = [
        float(hfl_realistic["final_global_test_summary"]["macro_test_f1"]),
        float(iot_macro_stats[0]),
    ]
    macro_err = [0.0, float(iot_macro_stats[1])]
    weighted = [
        float(hfl_realistic["final_global_test_summary"]["weighted_test_f1"]),
        float(iot_weighted_stats[0]),
    ]
    weighted_err = [0.0, float(iot_weighted_stats[1])]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    b1 = ax.bar(
        x - width / 2,
        macro,
        width,
        yerr=macro_err,
        capsize=4,
        label="Macro F1",
        color="#3a86ff",
        edgecolor="black",
        linewidth=0.5,
    )
    b2 = ax.bar(
        x + width / 2,
        weighted,
        width,
        yerr=weighted_err,
        capsize=4,
        label="Weighted F1",
        color="#fb5607",
        edgecolor="black",
        linewidth=0.5,
    )

    for bars, errs in ((b1, macro_err), (b2, weighted_err)):
        for bar, err in zip(bars, errs):
            v = bar.get_height()
            ytxt = v + err + 0.03
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                ytxt,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1 score (global test set)")
    ax.set_title(
        "HFL FedAvg — IoT-style partial participation vs full participation "
        "(IoT bar = mean ±1σ over seeds {42, 0, 1}; check each JSON `rounds`)"
    )
    ax.legend(loc="lower left")
    save_fig(fig, output_dir, "iot_availability_comparison", dpi)


# --------------------------------------------------------------------------- #
# Figure 5 — FedProx mu sweep
# --------------------------------------------------------------------------- #


def _aggregate_fedprox_sweep(sweep_json: dict) -> List[Dict[str, Any]]:
    """Aggregate (mode=realistic, aggregator, mu) runs into mean/std macro F1."""
    runs = [r for r in sweep_json.get("runs", []) if r.get("ok")]
    grouped: Dict[tuple, List[float]] = {}
    for r in runs:
        if r.get("mode") != "realistic":
            continue
        key = (r["aggregator"], float(r["mu"]))
        grouped.setdefault(key, []).append(float(r["macro_f1"]))

    out: List[Dict[str, Any]] = []
    for (agg, mu), f1s in sorted(grouped.items()):
        out.append(
            {
                "aggregator": agg,
                "mu": mu,
                "macro_f1_mean": mean(f1s),
                "macro_f1_std": pstdev(f1s) if len(f1s) > 1 else 0.0,
                "n_seeds": len(f1s),
            }
        )
    return out


def fig_fedprox_mu_sweep(
    sweep: Optional[List[Dict[str, Any]]],
    output_dir: Path,
    dpi: int,
    source_tag: str,
) -> None:
    if not sweep:
        print("  [skip] fedprox_mu_sweep: no aggregated sweep data")
        return

    # Split FedAvg baseline from FedProx points.
    fedavg = next(
        (row for row in sweep if row["aggregator"] == "fedavg"),
        None,
    )
    fedprox_rows = sorted(
        (row for row in sweep if row["aggregator"] == "fedprox"),
        key=lambda r: r["mu"],
    )

    if fedavg is None or not fedprox_rows:
        print("  [skip] fedprox_mu_sweep: incomplete sweep data")
        return

    mus = [r["mu"] for r in fedprox_rows]
    means = [r["macro_f1_mean"] for r in fedprox_rows]
    stds = [r["macro_f1_std"] for r in fedprox_rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    # FedAvg horizontal band: mean ± std.
    fa_mean = fedavg["macro_f1_mean"]
    fa_std = fedavg["macro_f1_std"]
    ax.axhspan(
        fa_mean - fa_std,
        fa_mean + fa_std,
        color="#3a86ff",
        alpha=0.15,
        label=f"FedAvg ±1σ ({fa_mean:.3f} ± {fa_std:.3f})",
    )
    ax.axhline(
        fa_mean,
        color="#3a86ff",
        linestyle="--",
        linewidth=1.5,
        label="FedAvg mean",
    )

    ax.errorbar(
        mus,
        means,
        yerr=stds,
        fmt="o-",
        color="#fb5607",
        ecolor="#fb5607",
        elinewidth=1.5,
        capsize=4,
        markersize=7,
        linewidth=1.5,
        label="FedProx (mean ± std)",
    )

    for mu, m, s in zip(mus, means, stds):
        ax.text(mu, m + s + 0.02, f"{m:.3f}", ha="center", fontsize=9)

    ax.set_xscale("log")
    ax.set_xlabel(r"FedProx proximal weight $\mu$ (log scale)")
    ax.set_ylabel("Macro F1 (realistic non-IID)")
    ax.set_title(
        f"FedProx $\\mu$ sweep vs FedAvg baseline — TON-IoT realistic ({source_tag})"
    )
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower left")
    save_fig(fig, output_dir, "fedprox_mu_sweep", dpi)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    args = parse_args()
    configure_style()

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output dir:   {args.output_dir}\n")

    # Load every input up-front; each figure handles its own missing data.
    drl_metrics = load_json_safe(
        PROJECT_ROOT / "reports" / "phase1" / "centralized_drl" / "drl_test_metrics.json"
    )
    reports_fl_dir = PROJECT_ROOT / "federated" / "reports"
    hfl_controlled = load_hfl_fedavg_mode_report(reports_fl_dir, "controlled")
    hfl_semi = load_hfl_fedavg_mode_report(reports_fl_dir, "semi_controlled")
    hfl_realistic = load_hfl_fedavg_mode_report(reports_fl_dir, "realistic")
    iot_seeds = (42, 0, 1)
    iot_macro_list: list[float] = []
    iot_weighted_list: list[float] = []
    for sd in iot_seeds:
        doc = load_hfl_iot_realistic_report(
            reports_fl_dir,
            sd,
            IOT_REALISTIC_DEFAULT_ROUNDS,
            IOT_DEFAULT_MIN_ACTIVE_CLIENTS,
        )
        if doc is None:
            continue
        ts = doc.get("final_global_test_summary") or {}
        if "macro_test_f1" in ts:
            iot_macro_list.append(float(ts["macro_test_f1"]))
            iot_weighted_list.append(float(ts["weighted_test_f1"]))
    iot_macro_stats: Optional[tuple[float, float]] = None
    iot_weighted_stats: Optional[tuple[float, float]] = None
    if iot_macro_list:
        iot_macro_stats = (mean(iot_macro_list), pstdev(iot_macro_list) if len(iot_macro_list) > 1 else 0.0)
        iot_weighted_stats = (
            mean(iot_weighted_list),
            pstdev(iot_weighted_list) if len(iot_weighted_list) > 1 else 0.0,
        )

    fedprox_sweep: Optional[List[Dict[str, Any]]] = None
    fedprox_source = "fallback"
    if not args.skip_fedprox:
        sweep_json = load_json_safe(
            PROJECT_ROOT / "reports" / "phase2" / "fedprox_sweep_summary.json"
        )
        if sweep_json is not None:
            fedprox_sweep = _aggregate_fedprox_sweep(sweep_json)
            cfg = sweep_json.get("config", {})
            fedprox_source = (
                f"{len(cfg.get('seeds', [])) or '?'} seeds, "
                f"device={cfg.get('device', '?')}"
            )
        else:
            fedprox_sweep = FEDPROX_FALLBACK
            fedprox_source = "fallback table"

    print("\nRendering figures:")
    fig_headline_comparison(drl_metrics, hfl_realistic, args.output_dir, args.dpi)
    fig_drl_confusion_matrices(drl_metrics, args.output_dir, args.dpi)
    fig_drl_action_distribution(drl_metrics, args.output_dir, args.dpi)
    fig_hfl_modes_comparison(
        hfl_controlled, hfl_semi, hfl_realistic, args.output_dir, args.dpi
    )
    if not args.skip_iot_availability:
        fig_iot_availability_comparison(
            hfl_realistic, iot_macro_stats, iot_weighted_stats, args.output_dir, args.dpi
        )
    if not args.skip_fedprox:
        fig_fedprox_mu_sweep(fedprox_sweep, args.output_dir, args.dpi, fedprox_source)

    print(f"\nAll figures written under: {args.output_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
