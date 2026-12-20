"""LaTeX tables, TikZ/pgfplots figures and value macros from ``results.json``.

Every file in ``<campaign>/tex/`` can be ``\\input`` into the paper:

* ``tab_*.tex``  a ``tabular`` (booktabs) without the float, so the paper
  keeps its own caption and label;
* ``fig_*.tex``  a ``tikzpicture`` with the data inline (pgfplots);
* ``results_macros.tex``  one ``\\RSval{key}`` value per number, for the
  numbers quoted in the text.

A cell shows mean and the half-width of the 95% Student-t interval over
seeds. A cell built from fewer seeds than the campaign plans carries a
small ``(n/N)`` mark, so a partial table cannot be mistaken for the final one.
Preamble needed by the paper: booktabs, amssymb, xcolor, and
``\\usepackage{pgfplots}\\pgfplotsset{compat=1.18}``
``\\usepgfplotslibrary{fillbetween,groupplots}``.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PREAMBLE_HINT = (
    "% Needs: \\usepackage{booktabs,amssymb,xcolor,pgfplots}\n"
    "%        \\pgfplotsset{compat=1.18}\\usepgfplotslibrary{fillbetween,groupplots}\n"
)

METRIC_SHORT: Dict[str, str] = {
    "micro_test_f1": "f1",
    "micro_test_accuracy": "acc",
    "micro_test_precision": "prec",
    "micro_test_recall": "rec",
    "micro_test_specificity": "spec",
    "micro_test_fpr": "fpr",
    "micro_test_balanced_accuracy": "balacc",
    "micro_test_mcc": "mcc",
    "macro_test_f1": "macrof1",
    "macro_test_accuracy": "macroacc",
    "weighted_test_f1": "wf1",
    "weighted_test_accuracy": "wacc",
    "total_tp": "tp",
    "total_tn": "tn",
    "total_fp": "fp",
    "total_fn": "fn",
    "weighted_observe_action_rate": "defer",
    # centralized notebook runner
    "accuracy": "acc",
    "precision": "prec",
    "recall": "rec",
    "f1": "f1",
    "fpr": "fpr",
    "specificity": "spec",
    "defer_rate": "defer",
    "post_guard_defer_share": "postguard",
}

RUN_ALL_LABELS: Dict[str, Tuple[str, str]] = {
    # key: (job stem used in macro names, row label)
    "centralized_rf": ("rf", "Centralized random forest"),
    "centralized_drl": ("cdqn", "Centralized DRL (DQN)"),
    "local_only_drl": ("local", "Local-only DRL (DQN)"),
    "standard_hfl": ("mlp", "Supervised HFL (MLP)"),
    "fedavg_drl": ("pa", "Parameter averaging + DRL"),
    "hfl_drl": ("hfldrl", "HFL + DRL (M2 + M3)"),
}

CLAIM_TEXT = {
    "cloud_beats_fog_pool": "cloud $>$ fog pool",
    "fog_pool_beats_cloud": "fog pool $>$ cloud",
    "no_hierarchical_gain": "no gain",
    "seeds_disagree": "seeds disagree",
    "unmeasured": "unmeasured",
}

SUPERVISED_LABELS: Dict[str, str] = {
    "mlp-ctrl": "Controlled",
    "mlp-semi": "Semi-controlled",
    "mlp-real": "Realistic (R8)",
    "lstm": "LSTM",
    "gru": "GRU",
    "gru-imp": "Improved GRU",
}


# ------------------------------------------------------------------ format


def _fmt(value: Optional[float], nd: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "--"
    value = float(value)
    if abs(value) >= 100:
        return f"{value:,.0f}".replace(",", "{,}")
    text = f"{value:.{nd}f}"
    return "$-$" + text[1:] if text.startswith("-") else text


def _fmt_half(half: float, nd: int = 3) -> str:
    if abs(half) >= 100:
        return f"{half:,.0f}".replace(",", "{,}")
    text = f"{half:.{nd}f}"
    return text[1:] if text.startswith("0.") else text


def half_width(stat: Mapping[str, Any]) -> Optional[float]:
    lo, hi = stat.get("ci95_low"), stat.get("ci95_high")
    if lo is None or hi is None:
        return None
    return (float(hi) - float(lo)) / 2.0


def cell(stat: Optional[Mapping[str, Any]], expected: int, nd: int = 3) -> str:
    if not stat or stat.get("mean") is None:
        return "--"
    text = _fmt(stat["mean"], nd)
    half = half_width(stat)
    if half is not None:
        text += r"{\scriptsize$\,\pm\,$" + _fmt_half(half, nd) + "}"
    n = int(stat.get("n") or 0)
    if expected and n < expected:
        text += r"\textsuperscript{\tiny(" + f"{n}/{expected}" + ")}"
    return text


def plain_pm(stat: Optional[Mapping[str, Any]], nd: int = 3) -> str:
    if not stat or stat.get("mean") is None:
        return "--"
    half = half_width(stat)
    text = _fmt(stat["mean"], nd)
    return text if half is None else f"{text}\\,$\\pm$\\,{_fmt_half(half, nd)}"


def client_label(cid: str) -> str:
    cid = str(cid)
    return "." + cid.rsplit(".", 1)[-1] if cid.count(".") == 3 else cid.replace("_", r"\_")


def profile_label(profile: Optional[str]) -> str:
    return str(profile or "").replace("_only", " only").replace("_", " ")


# ------------------------------------------------------------------ files


class TexWriter:
    def __init__(self, out_dir: Path, campaign: str, expected_seeds: int, progress: str):
        self.out_dir = out_dir
        self.campaign = campaign
        self.expected = expected_seeds
        self.progress = progress
        self.written: List[Path] = []
        self.macros: Dict[str, str] = {}
        out_dir.mkdir(parents=True, exist_ok=True)

    def header(self, what: str) -> str:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        return (
            f"% {what}\n"
            f"% Generated by vm/latex.py, campaign '{self.campaign}', {stamp}; jobs done: {self.progress}.\n"
            "% Do not edit: rerun `python -m vm.runner collect`.\n"
        )

    def write(self, name: str, body: str, what: str) -> None:
        path = self.out_dir / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.header(what) + body.rstrip() + "\n", encoding="utf-8")
        tmp.replace(path)
        self.written.append(path)

    def macro(self, key: str, value: str) -> None:
        self.macros[key] = value

    def stat_macros(self, prefix: str, metrics: Mapping[str, Mapping[str, Any]], nd: int = 3) -> None:
        for key, stat in metrics.items():
            short = METRIC_SHORT.get(key)
            if not short or not stat or stat.get("mean") is None:
                continue
            digits = 1 if short in {"tp", "tn", "fp", "fn"} else nd
            self.macro(f"{prefix}.{short}.mean", _fmt(stat["mean"], digits))
            half = half_width(stat)
            if half is not None:
                self.macro(f"{prefix}.{short}.ci", _fmt_half(half, digits))
            self.macro(f"{prefix}.{short}.pm", plain_pm(stat, digits))
            self.macro(f"{prefix}.{short}.n", str(int(stat.get("n") or 0)))


def _tabular(colspec: str, header: Sequence[str], rows: Sequence[Sequence[str]], tabcolsep: str = "3pt", extra_header: str = "") -> str:
    lines = [
        "{\\setlength{\\tabcolsep}{" + tabcolsep + "}%",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
    ]
    if extra_header:
        lines.append(extra_header)
    lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        if row and row[0] == "\\midrule":
            lines.append("\\midrule")
            continue
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ tables


def table_central_nb(tw: TexWriter, res: Mapping[str, Any]) -> None:
    data = res.get("central_nb") or {}
    keys = ["accuracy", "precision", "recall", "f1", "fpr", "defer_rate", "post_guard_defer_share"]
    rows = []
    for algo in ("DQN", "PPO", "A2C"):
        entry = data.get(algo)
        metrics = (entry or {}).get("metrics") or {}
        rows.append([algo] + [cell(metrics.get(k), tw.expected) for k in keys])
        tw.stat_macros(f"cnb.{algo.lower()}", metrics)
    tw.write(
        "tab_centralized_drl.tex",
        _tabular(
            "@{}lrrrrrrr@{}",
            ["Agent", "Acc", "Prec", "Rec", "F1", "FPR", "Defer", "Post-guard"],
            rows,
        ),
        "Centralized gateway DRL, test split (notebook runner). Defer = Observe share of "
        "executed steps; post-guard = share of executed Observe chosen after the guard opened.",
    )


def table_rb5_matrix(tw: TexWriter, res: Mapping[str, Any]) -> None:
    run_all = res.get("run_all") or {}
    fog = res.get("fog") or {}
    keys = [
        "micro_test_specificity",
        "micro_test_recall",
        "micro_test_balanced_accuracy",
        "micro_test_f1",
        "micro_test_mcc",
        "macro_test_f1",
    ]
    rows = []
    for key, (stem, label) in RUN_ALL_LABELS.items():
        metrics = (run_all.get(key) or {}).get("metrics") or {}
        rows.append([label] + [cell(metrics.get(k), tw.expected) for k in keys])
        tw.stat_macros(f"rb5.{stem}", metrics)
    if fog.get("fog_pooled_metrics"):
        rows.append(["\\midrule"])
        rows.append(
            ["Fog-pooled detector (per fog domain)"]
            + [cell(fog["fog_pooled_metrics"].get(k), tw.expected) if k != "macro_test_f1" else "--" for k in keys]
        )
        rows.append(
            ["HFL + DRL, two fogs (M2, M3 off)"]
            + [cell((fog.get("cloud_metrics") or {}).get(k), tw.expected) for k in keys]
        )
    tw.write(
        "tab_rb5_matrix.tex",
        _tabular(
            "@{}lrrrrrr@{}",
            ["Approach (RB5)", "Spec", "Rec", "Bal.\\ acc", "F1", "MCC", "Macro F1"],
            rows,
        ),
        "All approaches on cohort RB5. Pooled (micro) metrics are the safety headline; "
        "macro F1 is listed last and is not.",
    )


def table_fed_drl_rb5(tw: TexWriter, res: Mapping[str, Any]) -> None:
    """Layout of the paper's Table 13 (tab:fed-drl-matrix)."""
    run_all = res.get("run_all") or {}
    fog = res.get("fog") or {}
    keys = [
        "micro_test_f1",
        "micro_test_accuracy",
        "micro_test_precision",
        "micro_test_recall",
        "micro_test_specificity",
        "micro_test_fpr",
        "micro_test_mcc",
    ]
    yes, no = "\\checkmark", "--"
    spec = [
        ("Local-only DRL (non-global reference)", no, no, (run_all.get("local_only_drl") or {}).get("metrics")),
        ("Fog-pooled centralized (per fog domain)", no, no, fog.get("fog_pooled_metrics")),
        ("\\textbf{Hierarchical FL + DRL}", yes, yes, (run_all.get("hfl_drl") or {}).get("metrics")),
        ("Parameter averaging + DRL", no, no, (run_all.get("fedavg_drl") or {}).get("metrics")),
    ]
    rows = [[label, m2, m3] + [cell((m or {}).get(k), tw.expected) for k in keys] for label, m2, m3, m in spec]
    tw.write(
        "tab_fed_drl_rb5.tex",
        _tabular(
            "@{}lccrrrrrrr@{}",
            ["Approach", "M2", "M3", "Micro F1", "Acc", "Prec", "Rec", "Spec", "FPR", "MCC"],
            rows,
            tabcolsep="2.5pt",
        ),
        "Federated DRL on RB5 (paper Table 13 layout). Mean and 95% t half-width over seeds.",
    )


def table_fed_drl_r8(tw: TexWriter, res: Mapping[str, Any]) -> None:
    """Paper Table 12: parameter-averaged DQN on R8 = kappa level 0, plain arm."""
    cells = (res.get("kappa") or {}).get("cells") or {}
    keys = ["macro_test_f1", "weighted_test_f1", "micro_test_f1", "micro_test_specificity", "micro_test_mcc"]
    rows = []
    for arm, label in (("plain_fedavg", "Parameter averaging (DQN)"), ("cluster_and_within_fog_augmentation", "M2 + M3 (DQN)")):
        metrics = (cells.get(f"0|{arm}") or {}).get("metrics") or {}
        rows.append([label] + [cell(metrics.get(k), tw.expected) for k in keys])
    tw.write(
        "tab_fed_drl_r8.tex",
        _tabular("@{}lrrrrr@{}", ["Policy (R8)", "Macro F1", "Wt.\\ F1", "Pooled F1", "Spec", "MCC"], rows),
        "Federated DRL on R8 (kappa sweep level 0, no client collapsed).",
    )


def table_kappa(tw: TexWriter, res: Mapping[str, Any]) -> None:
    kappa = res.get("kappa") or {}
    cells = kappa.get("cells") or {}
    keys = ["micro_test_specificity", "micro_test_recall", "micro_test_f1", "micro_test_mcc"]
    rows = []
    arm_label = {"plain_fedavg": "Plain averaging", "cluster_and_within_fog_augmentation": "M2 + M3"}
    for level in kappa.get("levels") or []:
        idx = int(level["index"])
        tw.macro(f"r8.kappa.l{idx}.value", _fmt(level["kappa"]))
        tw.macro(f"r8.kappa.l{idx}.ncollapsed", str(level["n_collapsed"]))
        for arm, label in arm_label.items():
            entry = cells.get(f"{idx}|{arm}")
            metrics = (entry or {}).get("metrics") or {}
            short = "plain" if arm == "plain_fedavg" else "m23"
            tw.stat_macros(f"r8.kappa.l{idx}.{short}", metrics)
            rows.append([_fmt(level["kappa"]), str(level["n_collapsed"]), label] + [cell(metrics.get(k), tw.expected) for k in keys])
    for arm, info in (kappa.get("thresholds") or {}).items():
        short = "plain" if arm == "plain_fedavg" else "m23"
        value = info.get("smallest_kappa_specificity_zero")
        tw.macro(f"r8.kappa.threshold.{short}", _fmt(value) if value is not None else "none")
    tw.write(
        "tab_kappa_sweep.tex",
        _tabular(
            "@{}rclrrrr@{}",
            ["$\\kappa$", "Collapsed", "Arm", "Spec", "Rec", "F1", "MCC"],
            rows,
        ),
        "Skew sweep on the fixed R8 pool: mixed clients collapsed to their majority label.",
    )


def table_fedprox(tw: TexWriter, res: Mapping[str, Any]) -> None:
    prox = res.get("fedprox") or {}
    keys = ["micro_test_specificity", "micro_test_recall", "micro_test_f1", "micro_test_mcc"]
    rows = []
    ref = prox.get("reference_mu0")
    if ref:
        rows.append(["0 (plain averaging)"] + [cell(ref["metrics"].get(k), tw.expected) for k in keys])
        tw.stat_macros("prox.mu0", ref["metrics"])
    for _key, entry in sorted((prox.get("mus") or {}).items(), key=lambda kv: kv[1]["mu"]):
        mu = float(entry["mu"])
        rows.append([f"{mu:g}"] + [cell(entry["metrics"].get(k), tw.expected) for k in keys])
        tw.stat_macros("prox.mu" + f"{mu:g}".replace(".", "p").replace("-", "m"), entry["metrics"])
    tw.write(
        "tab_fedprox_drl.tex",
        _tabular("@{}lrrrr@{}", ["$\\mu$", "Spec", "Rec", "F1", "MCC"], rows),
        "Client-side proximal term on the DRL trainer, RB5, plain averaging at the cloud.",
    )


def table_fog(tw: TexWriter, res: Mapping[str, Any]) -> None:
    fog = res.get("fog") or {}
    rows = []
    for seed_row in sorted(fog.get("per_seed") or [], key=lambda r: r.get("seed", 0)):
        per_fog = {int(f["fog_id"]): f.get("specificity") for f in seed_row.get("per_fog") or []}
        gap = seed_row.get("gap") or {}
        rows.append(
            [str(seed_row.get("seed"))]
            + [_fmt(per_fog.get(i)) for i in sorted(per_fog)]
            + [_fmt(gap.get("mean_fog_specificity")), _fmt(seed_row.get("cloud_specificity")), _fmt(gap.get("gap")), CLAIM_TEXT.get(str(seed_row.get("hierarchical_claim")), "--")]
        )
    n_fogs = max((len(r.get("per_fog") or []) for r in fog.get("per_seed") or []), default=2)
    if rows:
        rows.append(["\\midrule"])
        rows.append(
            ["Mean"]
            + ["" for _ in range(n_fogs)]
            + [cell(fog.get("mean_fog_specificity"), tw.expected), cell(fog.get("cloud_specificity"), tw.expected), cell(fog.get("gap"), tw.expected), CLAIM_TEXT.get(str(fog.get("hierarchical_claim")), "--")]
        )
    for name in ("mean_fog_specificity", "cloud_specificity", "gap"):
        stat = fog.get(name)
        if stat and stat.get("mean") is not None:
            tw.macro(f"fog.{name.replace('_', '')}.pm", plain_pm(stat))
    tw.macro("fog.claim", CLAIM_TEXT.get(str(fog.get("hierarchical_claim")), "unmeasured"))
    tw.stat_macros("fog.pooled", fog.get("fog_pooled_metrics") or {})
    tw.stat_macros("fog.cloud", fog.get("cloud_metrics") or {})
    fog_cols = [f"Fog {i}" for i in range(n_fogs)]
    tw.write(
        "tab_fog_controls.tex",
        _tabular(
            "@{}l" + "r" * n_fogs + "rrrl@{}",
            ["Seed"] + fog_cols + ["Mean fog", "Cloud", "Gap", "Reading"],
            rows,
        ),
        "Pooled specificity of each fog's own detector against the two-fog hierarchical policy (M3 off).",
    )


def table_supervised(tw: TexWriter, res: Mapping[str, Any]) -> None:
    sup = res.get("supervised") or {}
    keys = ["macro_test_accuracy", "macro_test_f1", "weighted_test_accuracy", "weighted_test_f1", "micro_test_f1", "micro_test_specificity", "micro_test_mcc"]
    regimes, sequences = [], []
    for cfg, label in SUPERVISED_LABELS.items():
        entry = sup.get(cfg) or {}
        metrics = entry.get("metrics") or {}
        tw.stat_macros(f"sup.{cfg}", metrics)
        k = str(entry.get("n_clients") or "--")
        row = [label, k] + [cell(metrics.get(key), tw.expected) for key in keys]
        (regimes if cfg.startswith("mlp") else sequences).append(row)
    header = ["", "$K$", "Acc", "F1", "Acc", "F1", "F1", "Spec", "MCC"]
    group = "& & \\multicolumn{2}{c}{Macro} & \\multicolumn{2}{c}{Weighted} & \\multicolumn{3}{c}{Pooled} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}"
    tw.write(
        "tab_supervised_regimes.tex",
        _tabular("@{}lcrrrrrrr@{}", ["Regime (MLP)"] + header[1:], regimes, extra_header=group),
        "Supervised hierarchical aggregation across cohort regimes (MLP).",
    )
    tw.write(
        "tab_sequence_models.tex",
        _tabular("@{}lcrrrrrrr@{}", ["Model (R8)"] + header[1:], sequences, extra_header=group),
        "Federated sequence models on R8, sequence length 10.",
    )


def table_perclient(tw: TexWriter, res: Mapping[str, Any]) -> None:
    run_all = res.get("run_all") or {}
    pa = {r["client_id"]: r for r in (run_all.get("fedavg_drl") or {}).get("per_client_mean") or []}
    m23 = {r["client_id"]: r for r in (run_all.get("hfl_drl") or {}).get("per_client_mean") or []}
    ids = sorted(set(pa) | set(m23), key=lambda c: [int(x) if x.isdigit() else x for x in str(c).split(".")])
    rows = []
    for cid in ids:
        a, b = pa.get(cid) or {}, m23.get(cid) or {}
        profile = a.get("profile") or b.get("profile")
        rows.append(
            [client_label(cid), profile_label(profile)]
            + [_fmt(a.get(k), 1) for k in ("tp", "fn", "tn", "fp")]
            + [_fmt(b.get(k), 1) for k in ("tp", "fn", "tn", "fp")]
        )
    group = "& & \\multicolumn{4}{c}{PA} & \\multicolumn{4}{c}{M2 + M3} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}"
    tw.write(
        "tab_perclient_rb5.tex",
        _tabular("@{}llrrrrrrrr@{}", ["Client", "Profile", "TP", "FN", "TN", "FP", "TP", "FN", "TN", "FP"], rows, extra_header=group),
        "Per-client confusion counts on RB5, means over seeds (paper Table D3).",
    )


def table_config(tw: TexWriter, res: Mapping[str, Any]) -> None:
    settings = res.get("settings") or {}
    try:
        from federated.drl_gateway.fl_dqn_defaults import NET_ARCH, default_fl_reward_config

        rc = default_fl_reward_config()
        reward = {
            "r_+": rc.correct_reward,
            "p_FP": rc.false_positive_penalty,
            "p_FN": rc.false_negative_penalty,
            "c_o": rc.observe_cost,
        }
        arch = " $\\times$ ".join(str(int(w)) for w in NET_ARCH)
    except Exception:
        reward, arch = {}, "--"
    seeds = ", ".join(str(s) for s in settings.get("seeds") or [])

    def num(value: Any) -> str:
        return f"{int(value):,}".replace(",", "{,}") if value is not None else "--"

    rows = [
        ["Federated rounds (all paradigms)", "$T$", num(settings.get("rounds"))],
        ["Seeds", "", seeds or "--"],
        ["DRL steps per client per round", "$E$", num(settings.get("local_steps"))],
        ["Centralized DRL steps", "", num(settings.get("central_steps"))],
        ["Window length", "$W$", num(settings.get("window"))],
        ["Minimum observations (guard)", "$n_{\\min}$", "3"],
        ["Episode step bound", "$T_{\\max}$", num(settings.get("max_steps_episode"))],
        ["Test episodes per client", "", num(settings.get("eval_episodes"))],
        ["Personalization fine-tune steps", "", num(settings.get("finetune_steps"))],
        ["Discount factor", "$\\gamma$", "0.99"],
        ["Q-network hidden widths", "", arch],
        ["DQN minibatch", "$b$", "256"],
        ["DQN replay buffer", "", "$\\min(2\\cdot 10^5, \\max(1.2\\cdot 10^5, 8E))$"],
        ["DQN target update", "$\\tau$", "0.005, every step"],
        ["DQN learning rate (round 1 / later)", "", "$5\\cdot10^{-4}$ / $2\\cdot10^{-4}$"],
        ["Exploration fraction (round 1 / later)", "", "0.55 / 0.18"],
        ["Final $\\epsilon$ (round 1 / later)", "", "0.08 / 0.04"],
        ["Correct-decision reward", "$r_+$", _fmt(reward.get("r_+"), 2)],
        ["False-positive penalty", "$p_{\\mathrm{FP}}$", _fmt(reward.get("p_FP"), 2)],
        ["False-negative penalty", "$p_{\\mathrm{FN}}$", _fmt(reward.get("p_FN"), 2)],
        ["Observe cost", "$c_o$", _fmt(reward.get("c_o"), 2)],
        ["Blocked-terminal reward", "$r_\\varnothing$", "$-c_o$"],
    ]
    for key in ("rounds", "local_steps", "central_steps", "window", "max_steps_episode", "eval_episodes", "finetune_steps"):
        if settings.get(key) is not None:
            tw.macro(f"cfg.{key.replace('_', '')}", num(settings.get(key)))
    tw.macro("cfg.seeds", seeds or "--")
    tw.macro("cfg.nseeds", str(len(settings.get("seeds") or [])))
    for key, value in reward.items():
        tw.macro(f"cfg.reward.{key.replace('_', '').replace('+', 'plus')}", _fmt(value, 2))
    tw.write(
        "tab_config.tex",
        _tabular("@{}llr@{}", ["Parameter", "Symbol", "Value"], rows),
        "Configuration actually used by this campaign (budgets from the campaign settings; "
        "DQN values as coded in federated/client/local_drl_fedavg.py).",
    )


# ------------------------------------------------------------------ figures


def _coords(points: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"({x:g},{y:.6g})" for x, y in points)


def _clip(value: float, bounds: Tuple[Optional[float], Optional[float]]) -> float:
    lo, hi = bounds
    if lo is not None:
        value = max(value, lo)
    if hi is not None:
        value = min(value, hi)
    return value


def _band_and_line(
    stat_curve: Sequence[Mapping[str, Any]],
    color: str,
    legend: Optional[str],
    mark: str = "*",
    clip: Tuple[Optional[float], Optional[float]] = (None, None),
) -> str:
    """Mean line and a shaded 95% band, the band clipped to the value range."""
    mean = [(float(p["round_idx"]), float(p["mean"])) for p in stat_curve if p.get("mean") is not None]
    hi = [(float(p["round_idx"]), _clip(float(p["ci95_high"]), clip)) for p in stat_curve if p.get("ci95_high") is not None]
    lo = [(float(p["round_idx"]), _clip(float(p["ci95_low"]), clip)) for p in stat_curve if p.get("ci95_low") is not None]
    out = []
    if hi and lo and len(hi) == len(mean):
        tag = color.replace("!", "").replace(" ", "")
        out.append(f"\\addplot[name path={tag}hi, draw=none, forget plot] coordinates {{{_coords(hi)}}};")
        out.append(f"\\addplot[name path={tag}lo, draw=none, forget plot] coordinates {{{_coords(lo)}}};")
        out.append(f"\\addplot[{color}, opacity=0.2, forget plot] fill between[of={tag}hi and {tag}lo];")
    if mean:
        out.append(f"\\addplot[{color}, thick, mark={mark}, mark size=1pt] coordinates {{{_coords(mean)}}};")
        if legend:
            out.append(f"\\addlegendentry{{{legend}}}")
    return "\n".join(out)


AXIS_STYLE = (
    "width=\\columnwidth, height=4.2cm, grid=major, grid style={gray!20},"
    " tick label style={font=\\footnotesize}, label style={font=\\footnotesize},"
    " legend style={font=\\footnotesize, draw=none, fill=white, fill opacity=0.8, text opacity=1}"
)
# Legend centred under the axis, so it never hides a curve.
LEGEND_BELOW = "legend style={at={(0.5,-0.32)}, anchor=north, legend columns=2, /tikz/every even column/.append style={column sep=0.4cm}}"


def _round_axis(curves: Sequence[Sequence[Mapping[str, Any]]]) -> str:
    rounds = [int(p["round_idx"]) for c in curves for p in c or []]
    if not rounds:
        return ""
    first, last = min(rounds), max(rounds)
    step = max(1, round((last - first) / 6)) if last > first else 1
    return f"xmin={first}, xmax={max(last, first + 1)}, xtick distance={step}"


def _asym(stat: Mapping[str, Any], lo: float = 0.0, hi: float = 1.0) -> str:
    """pgfplots explicit error bar, clipped to [lo, hi]: ``+= (0,up) -= (0,down)``."""
    mean = float(stat["mean"])
    if stat.get("ci95_low") is None:
        return ""
    up = _clip(float(stat["ci95_high"]), (lo, hi)) - mean
    down = mean - _clip(float(stat["ci95_low"]), (lo, hi))
    return f" += (0,{max(up, 0.0):.6g}) -= (0,{max(down, 0.0):.6g})"


def figure_roundwise(tw: TexWriter, spec_curve: Sequence[Mapping[str, Any]], tn_curve: Sequence[Mapping[str, Any]], name: str, cohort: str) -> None:
    if not spec_curve:
        return
    last = spec_curve[-1]
    tw.macro(f"{cohort}.round.n", str(int(last["round_idx"])))
    tw.macro(f"{cohort}.round.spec.final.pm", plain_pm(last))
    if tn_curve:
        tw.macro(f"{cohort}.round.tn.final.pm", plain_pm(tn_curve[-1], 1))
    tn_top = max([float(p.get("ci95_high") or p.get("mean") or 0.0) for p in tn_curve] + [1.0])
    body = [
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[group style={group size=1 by 2, vertical sep=0.35cm, x descriptions at=edge bottom},",
        f"  {AXIS_STYLE}, height=3.4cm, xlabel={{Federated round}}, {_round_axis([spec_curve, tn_curve])}]",
        "\\nextgroupplot[ylabel={Specificity}, ymin=-0.05, ymax=1.05]",
        _band_and_line(spec_curve, "blue!70!black", None, clip=(0.0, 1.0)),
        f"\\nextgroupplot[ylabel={{True neg.}}, ymin=0, ymax={tn_top * 1.1:.6g}]",
        _band_and_line(tn_curve, "red!70!black", None, mark="square*", clip=(0.0, None)),
        "\\end{groupplot}",
        "\\end{tikzpicture}",
    ]
    tw.write(name, "\n".join(body), f"Round-wise pooled specificity and true negatives of parameter-averaged DQN ({cohort.upper()}); band = 95% t interval over seeds.")


def figure_statedep(tw: TexWriter, single: Sequence[Mapping[str, Any]], mixed: Sequence[Mapping[str, Any]], name: str, cohort: str) -> None:
    if not single and not mixed:
        return
    if single:
        tw.macro(f"{cohort}.statedep.single.final.pm", plain_pm(single[-1]))
    if mixed:
        tw.macro(f"{cohort}.statedep.mixed.final.pm", plain_pm(mixed[-1]))
    body = [
        "\\begin{tikzpicture}",
        f"\\begin{{axis}}[{AXIS_STYLE}, xlabel={{Federated round}}, ylabel={{State dependence}},",
        f"  ymin=-0.02, ymax=1.02, {_round_axis([single, mixed])}, {LEGEND_BELOW}]",
        _band_and_line(single, "red!70!black", "Single-class clients", mark="square*", clip=(0.0, 1.0)),
        _band_and_line(mixed, "blue!70!black", "Mixed clients", clip=(0.0, 1.0)),
        "\\end{axis}",
        "\\end{tikzpicture}",
    ]
    tw.write(name, "\n".join(body), f"State dependence of each local DQN policy before aggregation ({cohort.upper()}); 0 = constant action on the probe.")


def figure_skew(tw: TexWriter, res: Mapping[str, Any]) -> None:
    kappa = res.get("kappa") or {}
    cells = kappa.get("cells") or {}
    if not cells:
        return
    series = []
    for arm, label, color, mark in (
        ("plain_fedavg", "Plain averaging", "blue!70!black", "*"),
        ("cluster_and_within_fog_augmentation", "M2 + M3", "red!70!black", "square*"),
    ):
        pts = []
        for entry in sorted((e for e in cells.values() if e["arm"] == arm), key=lambda e: e["kappa"] or 0):
            stat = (entry.get("metrics") or {}).get("micro_test_specificity") or {}
            if stat.get("mean") is None or entry.get("kappa") is None:
                continue
            pts.append(f"({entry['kappa']:.4f},{stat['mean']:.6g}){_asym(stat)}")
        if pts:
            series.append(
                f"\\addplot+[{color}, mark={mark}, mark options={{fill={color}}}, thick, error bars/.cd, y dir=both, y explicit] coordinates {{{' '.join(pts)}}};\n\\addlegendentry{{{label}}}"
            )
    body = [
        "\\begin{tikzpicture}",
        f"\\begin{{axis}}[{AXIS_STYLE}, xlabel={{Single-class share $\\kappa$}}, ylabel={{Pooled specificity}},",
        f"  ymin=-0.05, ymax=1.05, {LEGEND_BELOW}]",
        *series,
        "\\end{axis}",
        "\\end{tikzpicture}",
    ]
    tw.write("fig_skew.tex", "\n".join(body), "Pooled specificity against kappa on the fixed R8 pool; bars = 95% t interval over seeds.")


def figure_fedprox(tw: TexWriter, res: Mapping[str, Any]) -> None:
    prox = res.get("fedprox") or {}
    mus = sorted((prox.get("mus") or {}).values(), key=lambda e: e["mu"])
    if not mus:
        return
    pts = []
    for entry in mus:
        stat = (entry.get("metrics") or {}).get("micro_test_specificity") or {}
        if stat.get("mean") is None:
            continue
        pts.append(f"({entry['mu']:g},{stat['mean']:.6g}){_asym(stat)}")
    lo_x = min(e["mu"] for e in mus) / 2.0
    hi_x = max(e["mu"] for e in mus) * 2.0
    ref_lines = []
    ref = (prox.get("reference_mu0") or {}).get("metrics", {}).get("micro_test_specificity") or {}
    if ref.get("mean") is not None:
        if ref.get("ci95_low") is not None:
            ref_lines += [
                f"\\addplot[name path=rhi, draw=none, domain={lo_x:g}:{hi_x:g}, samples=2, forget plot] {{{_clip(float(ref['ci95_high']), (0.0, 1.0)):.6g}}};",
                f"\\addplot[name path=rlo, draw=none, domain={lo_x:g}:{hi_x:g}, samples=2, forget plot] {{{_clip(float(ref['ci95_low']), (0.0, 1.0)):.6g}}};",
                "\\addplot[gray, opacity=0.2, forget plot] fill between[of=rhi and rlo];",
            ]
        ref_lines.append(f"\\addplot[gray, dashed, thick, domain={lo_x:g}:{hi_x:g}, samples=2] {{{ref['mean']:.6g}}};")
        ref_lines.append("\\addlegendentry{$\\mu=0$ (plain averaging)}")
    body = [
        "\\begin{tikzpicture}",
        f"\\begin{{axis}}[{AXIS_STYLE}, xmode=log, xlabel={{Proximal weight $\\mu$}}, ylabel={{Pooled specificity}},",
        f"  xmin={lo_x:g}, xmax={hi_x:g}, ymin=-0.05, ymax=1.05, {LEGEND_BELOW}]",
        *ref_lines,
        f"\\addplot+[blue!70!black, mark=*, thick, error bars/.cd, y dir=both, y explicit] coordinates {{{' '.join(pts)}}};",
        "\\addlegendentry{Proximal term on the DRL trainer}",
        "\\end{axis}",
        "\\end{tikzpicture}",
    ]
    tw.write("fig_fedprox_drl.tex", "\n".join(body), "Pooled specificity against the proximal weight on RB5; bars = 95% t interval over seeds.")


# ------------------------------------------------------------------ macros + preview


def write_macros(tw: TexWriter) -> None:
    lines = [
        "% Usage in the paper: \\input{results_macros} once, then \\RSval{rb5.pa.spec.pm} etc.",
        "% An undefined key prints a bold ?? instead of failing the build.",
        "\\makeatletter",
        "\\providecommand{\\RSval}[1]{\\ifcsname RS@#1\\endcsname\\csname RS@#1\\endcsname\\else\\textbf{??}\\fi}",
    ]
    for key in sorted(tw.macros):
        lines.append(f"\\expandafter\\def\\csname RS@{key}\\endcsname{{{tw.macros[key]}}}")
    lines.append("\\makeatother")
    tw.write("results_macros.tex", "\n".join(lines), "Every reported number as \\RSval{key}.")
    listing = ["key,value"] + [f"{k},\"{v}\"" for k, v in sorted(tw.macros.items())]
    (tw.out_dir / "results_macros.csv").write_text("\n".join(listing) + "\n", encoding="utf-8")


def write_preview(tw: TexWriter) -> None:
    tables = [p.name for p in tw.written if p.name.startswith("tab_")]
    figures = [p.name for p in tw.written if p.name.startswith("fig_")]
    body = [
        "\\documentclass[10pt]{article}",
        "\\usepackage[a4paper,landscape,margin=1.5cm]{geometry}",
        "\\usepackage{booktabs,amssymb,xcolor,pgfplots}",
        "\\pgfplotsset{compat=1.18}",
        "\\usepgfplotslibrary{fillbetween,groupplots}",
        "\\begin{document}",
        "\\input{results_macros}",
        f"\\section*{{Campaign {tw.campaign}: generated tables and figures}}",
        f"Jobs done: {tw.progress}. Example macro: \\RSval{{rb5.pa.spec.pm}}.",
    ]
    for name in tables:
        label = name.replace("_", "\\_")
        body += [
            "\\begin{table}[!htbp]\\centering\\small",
            f"\\texttt{{{label}}}\\par\\medskip",
            f"\\input{{{name}}}",
            "\\end{table}",
        ]
    for name in figures:
        label = name.replace("_", "\\_")
        body += [
            "\\begin{figure}[!htbp]\\centering",
            "\\begin{minipage}{8.5cm}\\centering",
            f"\\input{{{name}}}",
            f"\\par\\medskip\\texttt{{{label}}}",
            "\\end{minipage}",
            "\\end{figure}",
        ]
    body.append("\\end{document}")
    (tw.out_dir / "preview.tex").write_text("\n".join(body) + "\n", encoding="utf-8")


def write_all(campaign_dir: Path, results: Mapping[str, Any]) -> List[Path]:
    settings = results.get("settings") or {}
    progress = results.get("progress") or {}
    tw = TexWriter(
        campaign_dir / "tex",
        str(settings.get("campaign") or campaign_dir.name),
        expected_seeds=len(settings.get("seeds") or []),
        progress=f"{progress.get('done', 0)}/{progress.get('total', 0)}",
    )
    table_config(tw, results)
    table_central_nb(tw, results)
    table_rb5_matrix(tw, results)
    table_fed_drl_rb5(tw, results)
    table_fed_drl_r8(tw, results)
    table_kappa(tw, results)
    table_fedprox(tw, results)
    table_fog(tw, results)
    table_supervised(tw, results)
    table_perclient(tw, results)
    kappa = results.get("kappa") or {}
    figure_roundwise(tw, kappa.get("r8_round_specificity") or [], kappa.get("r8_round_true_negatives") or [], "fig_roundwise_r8.tex", "r8")
    figure_statedep(tw, kappa.get("r8_state_dependence_single") or [], kappa.get("r8_state_dependence_mixed") or [], "fig_statedep_r8.tex", "r8")
    pa = (results.get("run_all") or {}).get("fedavg_drl") or {}
    figure_roundwise(tw, pa.get("round_specificity") or [], pa.get("round_true_negatives") or [], "fig_roundwise_rb5.tex", "rb5")
    figure_statedep(tw, pa.get("round_state_dependence_single") or [], pa.get("round_state_dependence_mixed") or [], "fig_statedep_rb5.tex", "rb5")
    figure_skew(tw, results)
    figure_fedprox(tw, results)
    tw.macro("progress.done", str(progress.get("done", 0)))
    tw.macro("progress.total", str(progress.get("total", 0)))
    write_macros(tw)
    write_preview(tw)
    return tw.written
