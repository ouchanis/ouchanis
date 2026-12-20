"""Per-attack-type breakdown of the Random Forest baseline on TON-IoT.

The headline F1=0.996 we report for the Random Forest baseline hides a question
every thesis defender will ask: *which* attack types does it miss?  Since the
label column is binary (benign/malicious), the operationally meaningful
per-class metric is **recall (detection rate) per attack type**, plus
specificity / false-positive rate on the benign class.

This script:

1. Loads ``pfe-dataset-main/iot_dataset_clean.csv``.
2. Reproduces the **same** train/val/test split used in
   ``pfe-baseline-1-main`` (stratified, ``random_state=42``, ``test_size=0.20``).
3. Loads ``pfe-baseline-1-main/model/random_forest_final.joblib``.
4. Predicts on the test set and joins predictions back to the original
   ``type`` column.
5. Computes per-attack-type recall + TP/FN counts, and benign-class
   specificity + FP count.
6. Writes:

   * ``reports/per_class/random_forest.json``   — machine-readable
   * ``reports/per_class/random_forest.md``     — thesis-ready table
   * ``reports/figures/per_class_recall_RF.png`` (+ ``.pdf``) — horizontal
     bar chart sorted by recall

Usage
-----
::

    python federated/scripts/per_class_breakdown.py
    python federated/scripts/per_class_breakdown.py --model my_rf.joblib
                                                   --data my_clean.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    import joblib
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "joblib is required to load the Random Forest model. "
        "Install with: pip install joblib"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "pfe-baseline-1-main" / "model" / "random_forest_final.joblib"
)
DEFAULT_DATA_PATH = PROJECT_ROOT / "pfe-dataset-main" / "iot_dataset_clean.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "per_class"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Must mirror pfe-baseline-1-main/src/config.py exactly so we reproduce the
# same train/test split deterministically.
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "label"
AUX_TYPE_COL = "type"
DROP_COLUMNS = ["label", "type", "src_ip"]

CSV_DTYPE_MAP = {
    "src_ip":       "string",
    "proto":        "string",
    "ssl_version":  "string",
    "ssl_cipher":   "string",
    "ssl_resumed":  "string",
    "http_method":  "string",
    "http_version": "string",
    "type":         "string",
}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to the saved RF joblib. Default: {DEFAULT_MODEL_PATH}",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to iot_dataset_clean.csv. Default: {DEFAULT_DATA_PATH}",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for JSON + markdown. Default: {DEFAULT_OUTPUT_DIR}",
    )
    p.add_argument(
        "--fig-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help=f"Directory for the per-class recall figure. Default: {DEFAULT_FIG_DIR}",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="PNG output DPI (PDF is vector).",
    )
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Core logic
# --------------------------------------------------------------------------- #


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path, low_memory=False, dtype=CSV_DTYPE_MAP)


def reproduce_test_split(df: pd.DataFrame) -> pd.DataFrame:
    """Return the test slice with original index preserved.

    Mirrors the first ``train_test_split`` call in ``pfe-baseline-1-main`` —
    only the outer (train+val) / test split is needed here because the
    saved RF was retrained on train+val and evaluated on this exact test set.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing from dataset")

    drop_cols = [c for c in DROP_COLUMNS if c in df.columns]
    X = df.drop(columns=drop_cols, errors="ignore")
    y = df[TARGET_COL].astype(int)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Carry the original index forward so we can rejoin the ``type`` column.
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values
    test_df[AUX_TYPE_COL] = df.loc[X_test.index, AUX_TYPE_COL].values
    return test_df


def compute_per_class(
    y_true: np.ndarray, y_pred: np.ndarray, types: np.ndarray
) -> Dict[str, dict]:
    """Per-attack-type recall and benign-class specificity.

    Returns a dict keyed by attack type. Each entry contains:
        n_samples, n_correct, n_missed, recall (or specificity for benign).
    """
    out: Dict[str, dict] = {}

    unique_types = sorted(np.unique(types).tolist())

    for t in unique_types:
        mask = types == t
        n = int(mask.sum())
        yt = y_true[mask]
        yp = y_pred[mask]

        if t == "normal":
            # All samples here should be benign (label=0). Specificity =
            # fraction correctly classified as benign = 1 - FPR.
            n_correct = int((yp == 0).sum())
            n_misclassified = int((yp == 1).sum())
            out[t] = {
                "label_class": "benign",
                "n_samples": n,
                "n_correct": n_correct,
                "n_misclassified_as_attack": n_misclassified,
                "specificity": n_correct / n if n else float("nan"),
                "fpr": n_misclassified / n if n else float("nan"),
            }
        else:
            # All samples here should be malicious (label=1). Recall = TP/n.
            n_correct = int((yp == 1).sum())
            n_missed = int((yp == 0).sum())
            out[t] = {
                "label_class": "attack",
                "n_samples": n,
                "n_correct": n_correct,
                "n_missed": n_missed,
                "recall": n_correct / n if n else float("nan"),
                "miss_rate": n_missed / n if n else float("nan"),
            }

        # Sanity check: all samples of a given type should share one label.
        if yt.size and (yt.min() != yt.max()):
            out[t]["warning"] = (
                f"mixed labels for type={t}: "
                f"{int((yt == 0).sum())} benign + {int((yt == 1).sum())} attack"
            )

    return out


def write_markdown_table(
    per_class: Dict[str, dict],
    overall: Dict[str, float],
    out_path: Path,
    model_name: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort attacks by descending recall, normal first.
    attack_items = [(k, v) for k, v in per_class.items() if v["label_class"] == "attack"]
    attack_items.sort(key=lambda kv: kv[1]["recall"], reverse=True)
    normal_items = [(k, v) for k, v in per_class.items() if v["label_class"] == "benign"]

    lines: List[str] = []
    lines.append(f"# Per-attack-type breakdown — {model_name}\n")
    lines.append(
        f"Test set: **{overall['n_test_samples']:,}** flows "
        f"(test_size={TEST_SIZE}, random_state={RANDOM_STATE}, "
        f"stratified by label).\n"
    )
    lines.append(
        f"Headline binary metrics on this split: "
        f"accuracy=**{overall['accuracy']:.4f}**, "
        f"precision=**{overall['precision']:.4f}**, "
        f"recall=**{overall['recall']:.4f}**, "
        f"F1=**{overall['f1']:.4f}**.\n"
    )

    lines.append("## Attack-type recall (detection rate)\n")
    lines.append("| Attack type | # test flows | # detected (TP) | # missed (FN) | Recall |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, v in attack_items:
        lines.append(
            f"| {name} | {v['n_samples']:,} | {v['n_correct']:,} | "
            f"{v['n_missed']:,} | {v['recall']:.4f} |"
        )

    lines.append("\n## Benign class\n")
    lines.append("| Type | # test flows | # correct | # false alarms (FP) | Specificity | FPR |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, v in normal_items:
        lines.append(
            f"| {name} | {v['n_samples']:,} | {v['n_correct']:,} | "
            f"{v['n_misclassified_as_attack']:,} | "
            f"{v['specificity']:.4f} | {v['fpr']:.4f} |"
        )

    # Quick interpretation block — thesis-friendly.
    worst = min(attack_items, key=lambda kv: kv[1]["recall"]) if attack_items else None
    best = max(attack_items, key=lambda kv: kv[1]["recall"]) if attack_items else None
    if worst and best:
        lines.append(
            "\n## Interpretation\n"
            f"- Hardest attack class: **{worst[0]}** "
            f"(recall = {worst[1]['recall']:.4f}, "
            f"{worst[1]['n_missed']}/{worst[1]['n_samples']} missed).\n"
            f"- Easiest attack class: **{best[0]}** "
            f"(recall = {best[1]['recall']:.4f}).\n"
            f"- The overall headline recall ({overall['recall']:.4f}) is dominated "
            "by the high-frequency classes (injection, password, ddos); rare "
            "classes such as mitm/ransomware/backdoor deserve dedicated reporting.\n"
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {out_path.relative_to(PROJECT_ROOT)}")


def plot_per_class_recall(
    per_class: Dict[str, dict],
    fig_dir: Path,
    dpi: int,
    model_name: str,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    attack_items = [(k, v) for k, v in per_class.items() if v["label_class"] == "attack"]
    attack_items.sort(key=lambda kv: kv[1]["recall"])
    names = [k for k, _ in attack_items]
    recalls = [v["recall"] for _, v in attack_items]
    samples = [v["n_samples"] for _, v in attack_items]

    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.45 * len(names) + 1.5)))

    bar_colors = ["#fb5607" if r < 0.99 else "#8338ec" for r in recalls]
    bars = ax.barh(names, recalls, color=bar_colors, edgecolor="black", linewidth=0.5)

    for bar, r, n in zip(bars, recalls, samples):
        ax.text(
            min(r + 0.005, 0.985),
            bar.get_y() + bar.get_height() / 2,
            f"{r:.4f}  (n={n:,})",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Recall (TP / # test flows of this type)")
    ax.set_title(f"{model_name} — per-attack-type recall on TON-IoT test set")
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=0.7)
    plt.tight_layout()

    png_path = fig_dir / "per_class_recall_RF.png"
    pdf_path = fig_dir / "per_class_recall_RF.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png_path.relative_to(PROJECT_ROOT)} (+ .pdf)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    args = parse_args()

    if not args.model.is_file():
        print(
            f"ERROR: model not found: {args.model}\n"
            "Train it first via `python pfe-baseline-1-main/src/main.py`.",
            file=sys.stderr,
        )
        return 1

    print(f"Loading model:   {args.model}")
    model = joblib.load(args.model)

    print(f"Loading dataset: {args.data}")
    df = load_dataset(args.data)
    print(f"  dataset shape: {df.shape}")

    print("Reproducing test split (test_size=0.20, random_state=42, stratified)")
    test_df = reproduce_test_split(df)
    print(f"  test set:      {test_df.shape}")

    # Build X for the model: same drop_cols, ensure the pipeline sees exactly
    # the columns it was trained on. The fitted ColumnTransformer references
    # column names by string, so passing a DataFrame is the safest path.
    X_test = test_df.drop(columns=[TARGET_COL, AUX_TYPE_COL])
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)
    types = test_df[AUX_TYPE_COL].astype(str).to_numpy()

    print("Predicting...")
    y_pred = model.predict(X_test).astype(int)

    # Headline binary metrics on this exact split.
    tp = int(((y_pred == 1) & (y_test == 1)).sum())
    fn = int(((y_pred == 0) & (y_test == 1)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    tn = int(((y_pred == 0) & (y_test == 0)).sum())
    overall = {
        "n_test_samples": int(y_test.size),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy":  (tp + tn) / y_test.size,
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall":    tp / (tp + fn) if (tp + fn) else float("nan"),
        "f1":        2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),
        "fpr":       fp / (fp + tn) if (fp + tn) else float("nan"),
    }
    print(
        "  headline: "
        f"acc={overall['accuracy']:.4f} prec={overall['precision']:.4f} "
        f"rec={overall['recall']:.4f} F1={overall['f1']:.4f} "
        f"FPR={overall['fpr']:.4f}"
    )

    print("Computing per-attack-type breakdown...")
    per_class = compute_per_class(y_test, y_pred, types)

    # Write artifacts.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "random_forest.json"
    json_path.write_text(
        json.dumps(
            {
                "model": "random_forest",
                "model_path": str(args.model.relative_to(PROJECT_ROOT)),
                "split": {
                    "test_size": TEST_SIZE,
                    "random_state": RANDOM_STATE,
                    "stratified_by": TARGET_COL,
                },
                "overall": overall,
                "per_class": per_class,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  wrote {json_path.relative_to(PROJECT_ROOT)}")

    md_path = args.output_dir / "random_forest.md"
    write_markdown_table(per_class, overall, md_path, model_name="Random Forest")

    plot_per_class_recall(
        per_class, args.fig_dir, args.dpi, model_name="Random Forest"
    )

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
