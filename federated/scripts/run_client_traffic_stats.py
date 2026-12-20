"""Per-client traffic distribution stats for the federated thesis cohort.

Why this script exists
----------------------
Defense feedback: federated results across cluster / personalize-head /
pos-weight-cap configurations are almost identical on aggregate, **except**
that personalized-head helps a few specific clients more than others. To
explain *why* — and to back up the personalized-head claim — we need the
underlying per-client traffic distribution: how many flows each device has,
how skewed its benign/malicious balance is, which attack types dominate, and
how the temporal train/val/test split slices that.

This file produces those numbers in a thesis-ready shape:

- ``reports/phase4/client_traffic_stats.csv`` — one row per client with
  totals, class balance, dominant attack type, attack-type composition,
  median/mean traffic volume per flow, and the train/val/test split sizes
  the HFL loop actually consumes.
- ``reports/phase4/client_traffic_stats.md`` — a sorted Markdown table you
  can paste straight into a slide or email to the supervisor.
- ``reports/phase4/client_traffic_stats.json`` — the same payload as
  structured data, plus the cohort-level summary (sample-weight totals per
  profile, mean malicious rate, etc.) for programmatic downstream use.
- ``reports/phase4/client_traffic_stats__*.png`` — three quick bar charts
  (flows / malicious rate / per-profile sample count) you can drop directly
  into the deck.

Same partition / selection contract as ``run_hfl_training.py``
--------------------------------------------------------------
By default the script re-uses the **exact** same selection logic the
federated trainer applies (``partition_by_src_ip`` → ``select_useful_clients``
→ ``describe_selected_clients``) under ``--mode realistic --max-clients 8``,
so the resulting table maps row-for-row onto the clients that produced the
``training_loop_*.json`` reports. Pass ``--all-clients`` to ignore the
selection and dump every partitioned device (useful for the
"why did we exclude these IPs?" question).

Usage
-----
Default (matches the realistic 8-client thesis cohort)::

    python federated/scripts/run_client_traffic_stats.py

All partitioned devices (no selection)::

    python federated/scripts/run_client_traffic_stats.py --all-clients

Different cohort (e.g. controlled, 16 clients)::

    python federated/scripts/run_client_traffic_stats.py --mode controlled --max-clients 16

Skip the PNG bar charts::

    python federated/scripts/run_client_traffic_stats.py --no-plots
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.client.partition import (  # noqa: E402
    load_clean_dataframe,
    partition_by_src_ip,
    temporal_slice_per_device,
)
from federated.orchestration.hfl_simulation import (  # noqa: E402
    describe_selected_clients,
    select_useful_clients,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase4"
CSV_NAME = "client_traffic_stats.csv"
MD_NAME = "client_traffic_stats.md"
JSON_NAME = "client_traffic_stats.json"

# Columns that summarize "how much traffic this flow carried". Median is more
# robust than mean for these heavy-tailed counters; we report both so the
# supervisor can spot devices whose mean is dragged by a handful of large
# flows.
VOLUME_COLS = ("duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--mode",
        default="realistic",
        choices=["controlled", "semi_controlled", "realistic"],
        help="Selection regime — must match the regime used to produce the "
        "training_loop_*.json reports you want to interpret.",
    )
    p.add_argument(
        "--max-clients",
        type=int,
        default=8,
        help="Cap on how many clients to keep after selection.",
    )
    p.add_argument(
        "--min-flows",
        type=int,
        default=300,
        help="Minimum rows per src_ip to keep the device at partition time.",
    )
    p.add_argument(
        "--min-pos",
        type=int,
        default=50,
        help="Strict-controlled minimum positives per client.",
    )
    p.add_argument(
        "--min-neg",
        type=int,
        default=50,
        help="Strict-controlled minimum negatives per client.",
    )
    p.add_argument(
        "--semi-min-pos",
        type=int,
        default=10,
        help="Semi-controlled minimum positives per client.",
    )
    p.add_argument(
        "--semi-min-neg",
        type=int,
        default=10,
        help="Semi-controlled minimum negatives per client.",
    )
    p.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        help="Temporal-slice train fraction (matches HFL trainer).",
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.15,
        help="Temporal-slice val fraction (matches HFL trainer).",
    )
    p.add_argument(
        "--all-clients",
        action="store_true",
        help="Skip --mode selection and report every partitioned src_ip.",
    )
    p.add_argument(
        "--top-attack-types",
        type=int,
        default=3,
        metavar="K",
        help="How many attack-type fractions to surface per client in the "
        "CSV / Markdown columns (after 'dominant'). Falls back gracefully "
        "when a client has fewer distinct types.",
    )
    p.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Where to write CSV / MD / JSON / PNG outputs.",
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip the PNG bar charts (CSV/MD/JSON still produced).",
    )
    p.add_argument(
        "--show-table",
        action="store_true",
        help="Pretty-print the full per-client table to stdout when finished.",
    )
    return p.parse_args()


def _profile_for_counts(pos: int, neg: int) -> str:
    if pos == 0:
        return "benign_only"
    if neg == 0:
        return "malicious_only"
    return "mixed"


def _attack_type_breakdown(
    df_client: pd.DataFrame,
    top_k: int,
) -> Dict[str, Any]:
    """Counts and fractions for the ``type`` column (after dropping 'normal').

    The IoT dataset uses ``type='normal'`` for benign flows and an attack name
    for malicious flows. We report the attack-type mix conditioned on the
    malicious slice so the supervisor can see *which* attack a device is
    actually carrying — that is the dimension where the personalized head
    behaves differently across devices.
    """
    if "type" not in df_client.columns:
        return {
            "dominant_attack_type": None,
            "n_distinct_attack_types": 0,
            "attack_type_counts": {},
            "attack_type_fractions": {},
            "top_attack_fractions": [],
        }
    mal = df_client.loc[df_client["label"] == 1, "type"].dropna().astype(str)
    if len(mal) == 0:
        return {
            "dominant_attack_type": None,
            "n_distinct_attack_types": 0,
            "attack_type_counts": {},
            "attack_type_fractions": {},
            "top_attack_fractions": [],
        }
    counts = Counter(mal.tolist())
    total = float(sum(counts.values()))
    fractions = {k: float(v) / total for k, v in counts.items()}
    ordered = sorted(fractions.items(), key=lambda kv: kv[1], reverse=True)
    top_attacks = [
        {"type": str(k), "fraction": float(v), "count": int(counts[k])}
        for k, v in ordered[: max(0, int(top_k))]
    ]
    return {
        "dominant_attack_type": str(ordered[0][0]),
        "n_distinct_attack_types": int(len(counts)),
        "attack_type_counts": {str(k): int(v) for k, v in counts.items()},
        "attack_type_fractions": {str(k): float(v) for k, v in fractions.items()},
        "top_attack_fractions": top_attacks,
    }


def _proto_breakdown(df_client: pd.DataFrame) -> Dict[str, Any]:
    if "proto" not in df_client.columns:
        return {"proto_counts": {}, "proto_dominant": None}
    s = df_client["proto"].dropna().astype(str)
    if len(s) == 0:
        return {"proto_counts": {}, "proto_dominant": None}
    counts = Counter(s.tolist())
    dom = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[0][0]
    return {
        "proto_counts": {str(k): int(v) for k, v in counts.items()},
        "proto_dominant": str(dom),
    }


def _volume_stats(df_client: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for col in VOLUME_COLS:
        if col not in df_client.columns:
            continue
        s = pd.to_numeric(df_client[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if s.dropna().empty:
            out[f"{col}_mean"] = 0.0
            out[f"{col}_median"] = 0.0
            continue
        out[f"{col}_mean"] = float(s.mean())
        out[f"{col}_median"] = float(s.median())
    return out


def _split_sizes(
    df_client: pd.DataFrame,
    train_frac: float,
    val_frac: float,
) -> Dict[str, int]:
    train, val, test = temporal_slice_per_device(
        df_client, train_frac=float(train_frac), val_frac=float(val_frac)
    )
    return {
        "n_train_flows": int(len(train)),
        "n_val_flows": int(len(val)),
        "n_test_flows": int(len(test)),
        "n_train_pos": int((train["label"] == 1).sum()) if len(train) else 0,
        "n_train_neg": int((train["label"] == 0).sum()) if len(train) else 0,
        "n_val_pos": int((val["label"] == 1).sum()) if len(val) else 0,
        "n_val_neg": int((val["label"] == 0).sum()) if len(val) else 0,
        "n_test_pos": int((test["label"] == 1).sum()) if len(test) else 0,
        "n_test_neg": int((test["label"] == 0).sum()) if len(test) else 0,
    }


def _per_client_row(
    cid: str,
    df_client: pd.DataFrame,
    top_attacks_k: int,
    train_frac: float,
    val_frac: float,
) -> Dict[str, Any]:
    total = int(len(df_client))
    pos = int((df_client["label"] == 1).sum())
    neg = total - pos
    mal_rate = float(pos) / float(total) if total else 0.0
    pos_weight = (float(neg) / float(pos)) if pos > 0 else float("inf")
    attack = _attack_type_breakdown(df_client, top_attacks_k)
    proto = _proto_breakdown(df_client)
    volume = _volume_stats(df_client)
    splits = _split_sizes(df_client, train_frac=train_frac, val_frac=val_frac)
    return {
        "client_id": str(cid),
        "profile": _profile_for_counts(pos, neg),
        "n_flows": total,
        "n_benign": neg,
        "n_malicious": pos,
        "malicious_rate": mal_rate,
        "pos_weight_neg_over_pos": (
            float(pos_weight) if np.isfinite(pos_weight) else None
        ),
        **splits,
        **attack,
        **proto,
        **volume,
    }


def _cohort_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    profiles = Counter(r["profile"] for r in rows)
    total_flows = int(sum(r["n_flows"] for r in rows))
    total_pos = int(sum(r["n_malicious"] for r in rows))
    total_neg = int(sum(r["n_benign"] for r in rows))
    per_profile_flows: Dict[str, int] = {}
    for r in rows:
        per_profile_flows[r["profile"]] = (
            per_profile_flows.get(r["profile"], 0) + int(r["n_flows"])
        )
    attack_totals: Counter = Counter()
    for r in rows:
        for k, v in (r.get("attack_type_counts") or {}).items():
            attack_totals[k] += int(v)
    return {
        "n_clients": len(rows),
        "profile_counts": {k: int(v) for k, v in profiles.items()},
        "per_profile_total_flows": {k: int(v) for k, v in per_profile_flows.items()},
        "total_flows": total_flows,
        "total_benign_flows": total_neg,
        "total_malicious_flows": total_pos,
        "cohort_malicious_rate": (
            float(total_pos) / float(total_flows) if total_flows else 0.0
        ),
        "mean_client_malicious_rate": float(
            np.mean([r["malicious_rate"] for r in rows])
        ),
        "median_client_malicious_rate": float(
            np.median([r["malicious_rate"] for r in rows])
        ),
        "min_client_flows": int(min(r["n_flows"] for r in rows)),
        "max_client_flows": int(max(r["n_flows"] for r in rows)),
        "median_client_flows": int(np.median([r["n_flows"] for r in rows])),
        "attack_type_counts_cohort": {
            k: int(v) for k, v in attack_totals.most_common()
        },
    }


def _flat_top_attack_fields(row: Dict[str, Any], k: int) -> Dict[str, Any]:
    """Add top1/top2/.../topK columns for the CSV/MD flat view."""
    top = list(row.get("top_attack_fractions") or [])
    out: Dict[str, Any] = {}
    for i in range(int(k)):
        if i < len(top):
            out[f"top{i+1}_attack"] = top[i]["type"]
            out[f"top{i+1}_attack_fraction"] = float(top[i]["fraction"])
        else:
            out[f"top{i+1}_attack"] = ""
            out[f"top{i+1}_attack_fraction"] = 0.0
    return out


def _to_flat_dataframe(rows: List[Dict[str, Any]], top_k: int) -> pd.DataFrame:
    flat_rows: List[Dict[str, Any]] = []
    for r in rows:
        flat = {
            "client_id": r["client_id"],
            "profile": r["profile"],
            "n_flows": r["n_flows"],
            "n_benign": r["n_benign"],
            "n_malicious": r["n_malicious"],
            "malicious_rate": round(float(r["malicious_rate"]), 4),
            "pos_weight_neg_over_pos": (
                round(float(r["pos_weight_neg_over_pos"]), 4)
                if r["pos_weight_neg_over_pos"] is not None
                else float("nan")
            ),
            "n_train_flows": r["n_train_flows"],
            "n_val_flows": r["n_val_flows"],
            "n_test_flows": r["n_test_flows"],
            "n_train_pos": r["n_train_pos"],
            "n_train_neg": r["n_train_neg"],
            "n_val_pos": r["n_val_pos"],
            "n_val_neg": r["n_val_neg"],
            "n_test_pos": r["n_test_pos"],
            "n_test_neg": r["n_test_neg"],
            "dominant_attack_type": r.get("dominant_attack_type") or "",
            "n_distinct_attack_types": r.get("n_distinct_attack_types", 0),
            "proto_dominant": r.get("proto_dominant") or "",
        }
        flat.update(_flat_top_attack_fields(r, top_k))
        for col in VOLUME_COLS:
            mean_key = f"{col}_mean"
            med_key = f"{col}_median"
            if mean_key in r:
                flat[mean_key] = round(float(r[mean_key]), 4)
            if med_key in r:
                flat[med_key] = round(float(r[med_key]), 4)
        flat_rows.append(flat)
    df = pd.DataFrame(flat_rows)
    if not df.empty:
        df = df.sort_values(
            by=["profile", "n_flows"], ascending=[True, False]
        ).reset_index(drop=True)
    return df


def _write_markdown(
    md_path: Path,
    flat_df: pd.DataFrame,
    cohort: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    lines: List[str] = []
    lines.append("# Per-client traffic distribution stats\n")
    lines.append(
        "Same partition / selection contract as the HFL trainer "
        f"(`{Path('federated/scripts/run_hfl_training.py').as_posix()}`), so "
        "rows below map row-for-row onto the clients that produced the "
        "`training_loop_*.json` reports under `federated/reports/`."
    )
    lines.append("")
    lines.append(f"- Mode: `{args.mode}`  · Max clients: `{args.max_clients}`  · "
                 f"Min flows: `{args.min_flows}`")
    if not args.all_clients:
        lines.append(
            f"- Selection thresholds (controlled): min_pos=`{args.min_pos}`, "
            f"min_neg=`{args.min_neg}`  · semi: pos=`{args.semi_min_pos}`, "
            f"neg=`{args.semi_min_neg}`"
        )
    else:
        lines.append("- Selection: **all partitioned src_ip** "
                     "(no `select_useful_clients` filter)")
    lines.append(
        f"- Temporal split: train=`{args.train_frac}` · val=`{args.val_frac}` "
        f"· test=`{round(1.0 - args.train_frac - args.val_frac, 4)}`"
    )
    lines.append("")

    lines.append("## Cohort summary\n")
    if cohort:
        lines.append(f"- Clients: **{cohort['n_clients']}**")
        lines.append(
            "- Profile breakdown: "
            + ", ".join(
                f"`{k}`={v}" for k, v in cohort.get("profile_counts", {}).items()
            )
        )
        lines.append(
            f"- Total flows: **{cohort['total_flows']}** "
            f"(benign=`{cohort['total_benign_flows']}`, "
            f"malicious=`{cohort['total_malicious_flows']}`, "
            f"cohort malicious rate=`{cohort['cohort_malicious_rate']:.4f}`)"
        )
        lines.append(
            f"- Per-client flows: min=`{cohort['min_client_flows']}`, "
            f"median=`{cohort['median_client_flows']}`, "
            f"max=`{cohort['max_client_flows']}`"
        )
        lines.append(
            f"- Per-client malicious rate (mean / median across clients): "
            f"`{cohort['mean_client_malicious_rate']:.4f}` / "
            f"`{cohort['median_client_malicious_rate']:.4f}`"
        )
        atk = cohort.get("attack_type_counts_cohort") or {}
        if atk:
            top_atk = list(atk.items())[:6]
            lines.append(
                "- Top attack types in cohort: "
                + ", ".join(f"`{k}`={v}" for k, v in top_atk)
            )
    lines.append("")

    lines.append("## Per-client table\n")
    if flat_df.empty:
        lines.append("_No clients after selection._")
    else:
        # Compact MD table; full numeric detail lives in the CSV / JSON.
        compact_cols = [
            "client_id",
            "profile",
            "n_flows",
            "n_benign",
            "n_malicious",
            "malicious_rate",
            "pos_weight_neg_over_pos",
            "dominant_attack_type",
            "n_distinct_attack_types",
            "proto_dominant",
            "n_train_flows",
            "n_val_flows",
            "n_test_flows",
        ]
        compact = flat_df[[c for c in compact_cols if c in flat_df.columns]]
        # Limit the IP-y client_id width so the table stays readable on slides.
        header = "| " + " | ".join(compact.columns) + " |"
        separator = "|" + "|".join(["---"] * len(compact.columns)) + "|"
        lines.append(header)
        lines.append(separator)
        for _idx, row in compact.iterrows():
            cells: List[str] = []
            for c in compact.columns:
                val = row[c]
                if isinstance(val, float):
                    if np.isnan(val):
                        cells.append("—")
                    else:
                        cells.append(f"{val:.4f}")
                else:
                    cells.append(str(val))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(
            "_Full per-client columns (top-K attack fractions, traffic-volume "
            "mean/median per flow, per-split positive/negative counts) live in "
            f"`{CSV_NAME}` and `{JSON_NAME}`._"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _maybe_make_plots(
    flat_df: pd.DataFrame,
    output_dir: Path,
    args: argparse.Namespace,
) -> List[Path]:
    """Three quick bar charts (saved as PNG, no display)."""
    paths: List[Path] = []
    if args.no_plots or flat_df.empty:
        return paths
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - matplotlib is in requirements
        print(f"[plots] skipping (matplotlib unavailable: {exc})", flush=True)
        return paths

    # Stable color per profile so the three plots are visually consistent.
    profile_color = {
        "mixed": "#1f77b4",
        "malicious_only": "#d62728",
        "benign_only": "#2ca02c",
    }

    sorted_by_flows = flat_df.sort_values("n_flows", ascending=False).reset_index(
        drop=True
    )

    # 1) Flows per client (one bar per client, colored by profile).
    fig, ax = plt.subplots(figsize=(max(6.0, 0.4 * len(sorted_by_flows) + 4.0), 4.2))
    colors = [profile_color.get(p, "#888888") for p in sorted_by_flows["profile"]]
    ax.bar(range(len(sorted_by_flows)), sorted_by_flows["n_flows"], color=colors)
    ax.set_xticks(range(len(sorted_by_flows)))
    ax.set_xticklabels(sorted_by_flows["client_id"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Flows")
    ax.set_title("Flows per client (sorted)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=p)
        for p, c in profile_color.items()
        if p in set(sorted_by_flows["profile"])
    ]
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=8)
    fig.tight_layout()
    flows_path = output_dir / "client_traffic_stats__flows_per_client.png"
    fig.savefig(flows_path, dpi=140)
    plt.close(fig)
    paths.append(flows_path)

    # 2) Malicious rate per client (sorted by rate).
    sorted_by_rate = flat_df.sort_values("malicious_rate", ascending=False).reset_index(
        drop=True
    )
    fig, ax = plt.subplots(figsize=(max(6.0, 0.4 * len(sorted_by_rate) + 4.0), 4.2))
    colors = [profile_color.get(p, "#888888") for p in sorted_by_rate["profile"]]
    ax.bar(range(len(sorted_by_rate)), sorted_by_rate["malicious_rate"], color=colors)
    ax.set_xticks(range(len(sorted_by_rate)))
    ax.set_xticklabels(sorted_by_rate["client_id"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Malicious rate (pos / total)")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Per-client malicious-flow rate (sorted)")
    fig.tight_layout()
    rate_path = output_dir / "client_traffic_stats__malicious_rate.png"
    fig.savefig(rate_path, dpi=140)
    plt.close(fig)
    paths.append(rate_path)

    # 3) Stacked benign/malicious counts per client (sorted by total flows).
    fig, ax = plt.subplots(figsize=(max(6.0, 0.4 * len(sorted_by_flows) + 4.0), 4.2))
    benign = sorted_by_flows["n_benign"].to_numpy()
    malicious = sorted_by_flows["n_malicious"].to_numpy()
    xs = np.arange(len(sorted_by_flows))
    ax.bar(xs, benign, color="#2ca02c", label="benign")
    ax.bar(xs, malicious, bottom=benign, color="#d62728", label="malicious")
    ax.set_xticks(xs)
    ax.set_xticklabels(sorted_by_flows["client_id"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Flows")
    ax.set_title("Class balance per client (stacked)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    stacked_path = output_dir / "client_traffic_stats__class_balance_stacked.png"
    fig.savefig(stacked_path, dpi=140)
    plt.close(fig)
    paths.append(stacked_path)

    return paths


def main() -> int:
    args = parse_args()

    df = load_clean_dataframe()
    print(
        f"[client-stats] dataset rows={len(df):,}  unique src_ip="
        f"{df['src_ip'].nunique()}  label balance={dict(df['label'].value_counts())}",
        flush=True,
    )

    all_clients = partition_by_src_ip(df, min_flows=int(args.min_flows))
    print(
        f"[client-stats] partitioned src_ip count after min_flows={args.min_flows}: "
        f"{len(all_clients)}",
        flush=True,
    )

    if args.all_clients:
        selected_ids = list(all_clients.keys())
    else:
        selected_ids = select_useful_clients(
            all_clients,
            max_clients=int(args.max_clients),
            mode=str(args.mode),
            min_pos=int(args.min_pos),
            min_neg=int(args.min_neg),
            semi_min_pos=int(args.semi_min_pos),
            semi_min_neg=int(args.semi_min_neg),
        )

    if not selected_ids:
        print(
            "[client-stats] no clients to report (selection returned empty). "
            "Try --all-clients or relax --mode / thresholds.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    profiles = describe_selected_clients(all_clients, list(selected_ids))
    print(
        f"[client-stats] reporting {len(selected_ids)} clients "
        f"(mode={args.mode}, all_clients={args.all_clients})",
        flush=True,
    )
    print(
        "[client-stats] profile mix: "
        + ", ".join(
            f"{k}={v}"
            for k, v in Counter(p["profile"] for p in profiles.values()).items()
        ),
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    for cid in selected_ids:
        row = _per_client_row(
            cid=str(cid),
            df_client=all_clients[cid],
            top_attacks_k=int(args.top_attack_types),
            train_frac=float(args.train_frac),
            val_frac=float(args.val_frac),
        )
        rows.append(row)

    flat_df = _to_flat_dataframe(rows, top_k=int(args.top_attack_types))
    cohort = _cohort_summary(rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_NAME
    md_path = output_dir / MD_NAME
    json_path = output_dir / JSON_NAME

    flat_df.to_csv(csv_path, index=False, encoding="utf-8")
    _write_markdown(md_path, flat_df, cohort, args)
    json_path.write_text(
        json.dumps(
            {
                "args": {
                    "mode": args.mode,
                    "max_clients": int(args.max_clients),
                    "min_flows": int(args.min_flows),
                    "min_pos": int(args.min_pos),
                    "min_neg": int(args.min_neg),
                    "semi_min_pos": int(args.semi_min_pos),
                    "semi_min_neg": int(args.semi_min_neg),
                    "train_frac": float(args.train_frac),
                    "val_frac": float(args.val_frac),
                    "all_clients": bool(args.all_clients),
                    "top_attack_types": int(args.top_attack_types),
                },
                "cohort_summary": cohort,
                "per_client": rows,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    plot_paths = _maybe_make_plots(flat_df, output_dir, args)

    print()
    print(f"[client-stats] wrote {csv_path}")
    print(f"[client-stats] wrote {md_path}")
    print(f"[client-stats] wrote {json_path}")
    for p in plot_paths:
        print(f"[client-stats] wrote {p}")

    if args.show_table and not flat_df.empty:
        with pd.option_context(
            "display.max_rows",
            None,
            "display.max_columns",
            None,
            "display.width",
            200,
        ):
            print()
            print(flat_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
