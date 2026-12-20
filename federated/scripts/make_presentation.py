"""Generate the thesis defense PowerPoint deck.

Builds a 16:9 ``.pptx`` from the consolidated numbers in
``reports/THESIS_RESULTS.md`` and the figures already on disk under
``reports/figures/``. The structure mirrors the implementation tracks of
this repository:

    Title  ->  Context  ->  System architecture  ->
    Implementation (baselines, centralized DRL, hierarchical FL, challenges)  ->
    Results & comparison  ->  Limitations  ->  Future work / Q&A

The slide content is curated for a typical 25-30 minute defense: one
idea per slide, headline-style titles, sparse bullets (<=6 lines), and
figure-heavy implementation slides. Numbers come from ``THESIS_RESULTS``
to keep slides and thesis in sync.

Run from the repo root::

    python federated/scripts/make_presentation.py

Outputs ``reports/presentation/SEC_DT_MALWARE_DETECTION_defense.pptx``.
The script is idempotent: re-running overwrites the file in place.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt


REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
PHASE4_SUMMARY_JSON = REPO_ROOT / "reports" / "phase4" / "sequence_ablation_summary.json"


def _load_phase4_sequence_results() -> Dict[Tuple[str, str], Dict[str, float]]:
    """Best-effort load of LSTM/GRU ablation numbers; returns ``{}`` if absent.

    Keyed by ``(local_model, mode)``. When the sequence-ablation runner has
    not been executed yet, we fall back to the prior single LSTM number
    (Kaggle Phase-4 run, 5 rounds) wherever that row appears in the deck.
    The expected source file is the calibrated Phase-4 ablation
    (``--rounds 5 --seq-grad-clip 0.0``); see
    ``reports/phase4/sequence_calibration_findings.md`` for the rationale.
    """
    if not PHASE4_SUMMARY_JSON.exists():
        return {}
    try:
        payload = json.loads(PHASE4_SUMMARY_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for row in payload.get("rows", []) or []:
        key = (str(row.get("local_model")).lower(), str(row.get("mode")).lower())
        out[key] = {
            "macro_f1": float(row.get("macro_test_f1", 0.0)),
            "weighted_f1": float(row.get("weighted_test_f1", 0.0)),
            "rounds": int(row.get("rounds", 0)),
        }
    return out


SEQUENCE_RESULTS = _load_phase4_sequence_results()


def _seq_row(local_model: str, mode: str, fallback_macro: str, fallback_weighted: str,
             fallback_note: str) -> Tuple[str, str, str]:
    """Return ``(macro, weighted, note)`` for a sequence trainer + mode pair.

    Picks live numbers from ``reports/phase4/sequence_ablation_summary.json``
    when available (Phase-4 calibrated config: 5 rounds, no clipping,
    BCE pos_weight only), and falls back to the prior placeholder numbers
    otherwise. The Phase-4 calibration replaced earlier 15-round + clip +
    balanced-sampler experiments — see
    ``reports/phase4/sequence_calibration_findings.md``.
    """
    res = SEQUENCE_RESULTS.get((local_model.lower(), mode.lower()))
    if res is not None:
        return (
            f"{res['macro_f1']:.3f}",
            f"{res['weighted_f1']:.3f}",
            f"{res['rounds']} rounds, FedAvg, BCE pos_weight",
        )
    return (fallback_macro, fallback_weighted, fallback_note)
OUTPUT_DIR = REPO_ROOT / "reports" / "presentation"
OUTPUT_FILE = OUTPUT_DIR / "SEC_DT_MALWARE_DETECTION_defense.pptx"


# --- Visual identity -------------------------------------------------------

NAVY = RGBColor(0x0B, 0x2E, 0x4F)
TEAL = RGBColor(0x14, 0x88, 0x9B)
GREY_DARK = RGBColor(0x33, 0x33, 0x33)
GREY_MID = RGBColor(0x60, 0x6A, 0x77)
GREY_LIGHT = RGBColor(0xE8, 0xEC, 0xF1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT_GOOD = RGBColor(0x2E, 0x7D, 0x32)
ACCENT_WARN = RGBColor(0xEF, 0x6C, 0x00)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# --- Helpers ---------------------------------------------------------------


def _set_solid_fill(shape, rgb: RGBColor) -> None:
    """Apply a solid-fill background of color ``rgb`` to ``shape``."""
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb
    shape.line.fill.background()


def _add_rect(slide, left, top, width, height, rgb: RGBColor):
    """Convenience: add a solid-color rectangle (no border) to ``slide``."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    _set_solid_fill(shape, rgb)
    return shape


def _add_text(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    *,
    font: str = "Calibri",
    size: int = 18,
    bold: bool = False,
    color: RGBColor = GREY_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    """Add a single-paragraph text box with consistent typography defaults."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: Sequence[str | Tuple[int, str]],
    *,
    base_size: int = 18,
    color: RGBColor = GREY_DARK,
    bullet_char: str = "•",
):
    """Add bullet/sub-bullet list. Items can be a string or ``(indent, text)``."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            indent, text = item
        else:
            indent, text = 0, item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.level = indent
        prefix = "    " * indent + (bullet_char if indent == 0 else "–") + "  "
        run = p.add_run()
        run.text = prefix + text
        run.font.name = "Calibri"
        run.font.size = Pt(base_size if indent == 0 else base_size - 2)
        run.font.color.rgb = color
        run.font.bold = (indent == 0 and i == 0 and False)
        p.space_after = Pt(4)
    return tb


def _add_table(
    slide,
    left,
    top,
    width,
    height,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    highlight_rows: Iterable[int] = (),
    header_rgb: RGBColor = NAVY,
    alt_rgb: RGBColor = GREY_LIGHT,
    text_color: RGBColor = GREY_DARK,
    header_text_color: RGBColor = WHITE,
    font_size: int = 14,
):
    """Render a styled comparison table. ``highlight_rows`` colors a row's left bar."""
    n_cols = len(headers)
    n_rows = len(rows) + 1
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = tbl_shape.table

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_rgb
        tf = cell.text_frame
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
        run = p.add_run()
        run.text = h
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.bold = True
        run.font.color.rgb = header_text_color

    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = alt_rgb if r % 2 == 0 else WHITE
            tf = cell.text_frame
            tf.margin_left = Inches(0.08)
            tf.margin_right = Inches(0.08)
            tf.margin_top = Inches(0.04)
            tf.margin_bottom = Inches(0.04)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            run = p.add_run()
            run.text = val
            run.font.name = "Calibri"
            run.font.size = Pt(font_size)
            run.font.color.rgb = text_color
            run.font.bold = (r - 1) in highlight_rows

    for c in range(n_cols):
        tbl.columns[c].width = int(width / n_cols)
    return tbl_shape


def _add_header(slide, title: str, subtitle: str | None = None):
    """Add the standard title strip used on every content slide."""
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.08), TEAL)
    _add_text(
        slide,
        Inches(0.5),
        Inches(0.25),
        Inches(12.3),
        Inches(0.7),
        title,
        size=28,
        bold=True,
        color=NAVY,
    )
    if subtitle:
        _add_text(
            slide,
            Inches(0.5),
            Inches(0.9),
            Inches(12.3),
            Inches(0.4),
            subtitle,
            size=14,
            color=GREY_MID,
        )
    _add_rect(slide, Inches(0.5), Inches(1.25), Inches(1.2), Inches(0.04), TEAL)


def _add_footer(slide, page: int, total: int, section: str):
    """Add the page counter / section label footer."""
    _add_rect(slide, Inches(0), Inches(7.32), SLIDE_W, Inches(0.18), GREY_LIGHT)
    _add_text(
        slide,
        Inches(0.5),
        Inches(7.32),
        Inches(8),
        Inches(0.2),
        section,
        size=10,
        color=GREY_MID,
    )
    _add_text(
        slide,
        Inches(11.8),
        Inches(7.32),
        Inches(1.2),
        Inches(0.2),
        f"{page} / {total}",
        size=10,
        color=GREY_MID,
        align=PP_ALIGN.RIGHT,
    )


# --- Slide builders --------------------------------------------------------


@dataclass
class DeckState:
    prs: Presentation
    page: int = 0
    total: int = 0
    section: str = ""

    def blank(self):
        """Add a blank-layout slide; layouts vary by template so use index 6."""
        layout = self.prs.slide_layouts[6]
        slide = self.prs.slides.add_slide(layout)
        return slide


def _content_slide(state: DeckState, title: str, subtitle: str | None = None):
    state.page += 1
    slide = state.blank()
    _add_header(slide, title, subtitle)
    _add_footer(slide, state.page, state.total, state.section)
    return slide


def title_slide(state: DeckState):
    state.page += 1
    slide = state.blank()
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, SLIDE_H, NAVY)
    _add_rect(slide, Inches(0), Inches(5.2), SLIDE_W, Inches(0.06), TEAL)
    _add_text(
        slide,
        Inches(0.7),
        Inches(0.5),
        Inches(12),
        Inches(0.5),
        "End-of-Studies Project · Cybersecurity & Machine Learning",
        size=14,
        color=TEAL,
    )
    _add_text(
        slide,
        Inches(0.7),
        Inches(1.6),
        Inches(12),
        Inches(1.6),
        "IoT Malware Detection",
        size=54,
        bold=True,
        color=WHITE,
    )
    _add_text(
        slide,
        Inches(0.7),
        Inches(2.9),
        Inches(12),
        Inches(1.2),
        "Adaptive Intrusion Detection with\nDeep Reinforcement Learning and Hierarchical Federated Learning",
        size=24,
        color=GREY_LIGHT,
    )
    _add_text(
        slide,
        Inches(0.7),
        Inches(5.5),
        Inches(12),
        Inches(0.5),
        "Dataset: TON-IoT  ·  Track A: Centralized DRL IDS  ·  Track B: HFL (FedAvg / FedProx)",
        size=14,
        color=TEAL,
    )
    _add_text(
        slide,
        Inches(0.7),
        Inches(6.3),
        Inches(12),
        Inches(0.5),
        "Author: <Your Name>     Supervisor: <Supervisor>     Jury: <Members>",
        size=14,
        color=WHITE,
    )
    _add_text(
        slide,
        Inches(0.7),
        Inches(6.8),
        Inches(12),
        Inches(0.4),
        "<Institution>  ·  <Year>",
        size=14,
        color=WHITE,
    )


def outline_slide(state: DeckState):
    slide = _content_slide(state, "Outline")
    items = [
        "1.  Context & motivation",
        "2.  System architecture",
        "3.  Dataset & preprocessing",
        "4.  Implementation — Baselines (Random Forest, LSTM)",
        "5.  Implementation — Centralized DRL (DQN, A2C, PPO)",
        "6.  Implementation — Hierarchical FL (MLP, LSTM, DRL DQN local trainers)",
        "7.  Implementation challenges & how we solved them",
        "8.  Results & comparison",
        "9.  Limitations & future work",
    ]
    _add_bullets(
        slide,
        Inches(1.0),
        Inches(1.7),
        Inches(11),
        Inches(5.0),
        items,
        base_size=22,
        color=NAVY,
        bullet_char="",
    )


def section_divider(state: DeckState, number: str, title: str, caption: str):
    state.section = f"{number}. {title}"
    state.page += 1
    slide = state.blank()
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, SLIDE_H, NAVY)
    _add_rect(slide, Inches(0.5), Inches(3.0), Inches(0.15), Inches(1.8), TEAL)
    _add_text(
        slide,
        Inches(0.85),
        Inches(3.0),
        Inches(11),
        Inches(0.6),
        f"Section {number}",
        size=18,
        color=TEAL,
    )
    _add_text(
        slide,
        Inches(0.85),
        Inches(3.5),
        Inches(11),
        Inches(1.2),
        title,
        size=44,
        bold=True,
        color=WHITE,
    )
    _add_text(
        slide,
        Inches(0.85),
        Inches(4.7),
        Inches(11),
        Inches(0.6),
        caption,
        size=20,
        color=GREY_LIGHT,
    )


def slide_context(state: DeckState):
    slide = _content_slide(state, "IoT security is a moving target")
    _add_bullets(
        slide,
        Inches(0.6),
        Inches(1.6),
        Inches(7.3),
        Inches(5.0),
        [
            "Billions of constrained devices, weak update cadence, exposed network surface.",
            "Modern attacks chain stealthy stages: scan → exploit → C&C → exfiltration.",
            "Operational requirements rarely met by a single static classifier:",
            (1, "rare attack families (ransomware, MITM) need high recall"),
            (1, "false alarms are operationally expensive"),
            (1, "raw traffic must not leave the device for privacy / bandwidth reasons"),
        ],
        base_size=20,
    )
    _add_rect(slide, Inches(8.3), Inches(1.6), Inches(4.6), Inches(5.0), GREY_LIGHT)
    _add_text(
        slide,
        Inches(8.5),
        Inches(1.75),
        Inches(4.4),
        Inches(0.5),
        "Why this project matters",
        size=16,
        bold=True,
        color=NAVY,
    )
    _add_bullets(
        slide,
        Inches(8.5),
        Inches(2.3),
        Inches(4.3),
        Inches(4.3),
        [
            "Static ML ignores decision cost and time.",
            "Centralized training leaks per-device data.",
            "Real IoT traffic is highly non-IID.",
            "Defense needs adaptive + privacy-preserving learning, not just accuracy.",
        ],
        base_size=16,
        color=GREY_DARK,
    )


def slide_contributions(state: DeckState):
    slide = _content_slide(state, "Research goals & contributions")
    _add_text(
        slide,
        Inches(0.6),
        Inches(1.55),
        Inches(12),
        Inches(0.5),
        "Two complementary, separately measurable tracks on the same TON-IoT data.",
        size=18,
        color=GREY_MID,
    )

    def card(left, top, title, color, bullets):
        _add_rect(slide, left, top, Inches(6.0), Inches(4.5), GREY_LIGHT)
        _add_rect(slide, left, top, Inches(0.15), Inches(4.5), color)
        _add_text(slide, left + Inches(0.35), top + Inches(0.2),
                  Inches(5.5), Inches(0.5), title, size=20, bold=True, color=NAVY)
        _add_bullets(slide, left + Inches(0.35), top + Inches(0.85),
                     Inches(5.5), Inches(3.5), bullets, base_size=15)

    card(
        Inches(0.5), Inches(2.2), "Track A — Centralized DRL IDS", TEAL,
        [
            "Sequential IDS as a Gym MDP: window of 10 flows, 3 actions.",
            "Adds Observe action → cost-aware deferred decision.",
            "Shaped reward (FP / FN / Observe) tuned by ablation.",
            "Train DQN, A2C, PPO; honest comparison vs RF / LSTM.",
            "Surface per-fog policy collapse under non-IID partitions.",
        ],
    )
    card(
        Inches(6.85), Inches(2.2), "Track B — Hierarchical FL", ACCENT_WARN,
        [
            "Client (src_ip) → Fog → Cloud, FedAvg aggregation.",
            "Pluggable local trainers: MLP, LSTM, DRL (DQN/A2C/PPO).",
            "FedProx ablation (proximal term in supervised local loss).",
            "Three partition modes + IoT-style partial participation.",
            "Bit-reproducible seeding, JSON + figure pipeline.",
        ],
    )


def slide_architecture(state: DeckState):
    slide = _content_slide(state, "System architecture",
                           "Client → Fog → Cloud — raw flows never leave the device")

    def node(left, top, w, h, label, sub, color):
        _add_rect(slide, left, top, w, h, color)
        _add_text(slide, left, top + Inches(0.2), w, Inches(0.4),
                  label, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_text(slide, left, top + Inches(0.7), w, Inches(0.4),
                  sub, size=12, color=GREY_LIGHT, align=PP_ALIGN.CENTER)

    client_top = Inches(2.0)
    for i in range(4):
        node(
            Inches(0.7 + 0.0), Inches(1.6 + 1.2 * i),
            Inches(2.3), Inches(1.0),
            f"IoT client {i+1}",
            "local data + local trainer",
            NAVY if i % 2 == 0 else GREY_MID,
        )

    node(Inches(5.0), Inches(3.0), Inches(2.6), Inches(1.4),
         "Fog", "FedAvg over active clients", TEAL)
    node(Inches(9.4), Inches(3.0), Inches(2.6), Inches(1.4),
         "Cloud", "FedAvg over fogs + global eval", ACCENT_WARN)

    def arrow(left, top, width, text):
        a = slide.shapes.add_connector(1, left, top, left + width, top)
        a.line.color.rgb = GREY_MID
        a.line.width = Pt(2.5)
        _add_text(slide, left, top - Inches(0.35), width, Inches(0.3),
                  text, size=11, color=GREY_MID, align=PP_ALIGN.CENTER)

    for i in range(4):
        arrow(Inches(3.0), Inches(2.0 + 1.2 * i), Inches(2.0),
              "client → fog: ~14 KB" if i == 0 else "")
    arrow(Inches(7.6), Inches(3.7), Inches(1.8), "fog → cloud: ~14 KB")
    arrow(Inches(7.6), Inches(4.2), Inches(1.8), "cloud → broadcast")

    _add_text(
        slide, Inches(0.6), Inches(6.4), Inches(12), Inches(0.5),
        "≈ 142 KB / round · 5 rounds ≈ 710 KB total · wall time ~16 s on Kaggle T4 GPU.",
        size=13, color=GREY_MID,
    )


def slide_dataset(state: DeckState):
    slide = _content_slide(state, "Dataset: TON-IoT network flows",
                           "Single source of truth shared by all models")
    _add_bullets(
        slide,
        Inches(0.6),
        Inches(1.6),
        Inches(6.8),
        Inches(5.4),
        [
            "TON-IoT network traffic, cleaned in pfe-dataset-main/preprocess.py.",
            "≈ 95 K flows, 14 features after cleaning, binary label benign / malicious.",
            "9 attack types in the malicious class — recall reported per family.",
            "Federated partition: by src_ip (one client = one device).",
            "Sequential view (DRL): sliding window of 10 flows per IoT device.",
            "Train / val / test: stratified 70 / 15 / 15 (centralized) or per-device split.",
        ],
        base_size=18,
    )
    _add_rect(slide, Inches(7.8), Inches(1.6), Inches(5.1), Inches(5.0), GREY_LIGHT)
    _add_text(slide, Inches(8.0), Inches(1.75), Inches(4.8), Inches(0.5),
              "Why TON-IoT?", size=16, bold=True, color=NAVY)
    _add_bullets(
        slide,
        Inches(8.0),
        Inches(2.3),
        Inches(4.8),
        Inches(4.3),
        [
            "Real device-level provenance via src_ip.",
            "Mix of stealthy + volumetric attacks.",
            "Open + reproducible — supports thesis claims.",
            "Skewed class distribution → defensible limitations story.",
        ],
        base_size=14,
    )


def slide_baselines_overview(state: DeckState):
    slide = _content_slide(state, "Baselines — Random Forest & LSTM",
                           "Static classifiers on the same data, as upper-bound reference")

    def card(left, title, color, bullets):
        _add_rect(slide, left, Inches(1.55), Inches(6.0), Inches(4.4), GREY_LIGHT)
        _add_rect(slide, left, Inches(1.55), Inches(0.15), Inches(4.4), color)
        _add_text(slide, left + Inches(0.35), Inches(1.75),
                  Inches(5.4), Inches(0.5), title, size=20, bold=True, color=NAVY)
        _add_bullets(slide, left + Inches(0.35), Inches(2.35),
                     Inches(5.5), Inches(3.5), bullets, base_size=15)

    card(Inches(0.5), "Random Forest pipeline", TEAL, [
        "pfe-baseline-1-main/src/main.py.",
        "Stratified split + grid search, model selection on val F1.",
        "Diagnostics: feature importance, ablation, calibration.",
        "Stored: random_forest_final.joblib → reused for per-class study.",
        "Result: Acc 0.995, F1 0.996, FPR 0.0086.",
    ])
    card(Inches(6.85), "LSTM sequence baseline", ACCENT_WARN, [
        "pfe-baseline-2-main/src/main.py (PyTorch).",
        "Device-level sequences, BCE loss, early stop on val F1.",
        "Captures temporal patterns without RL machinery.",
        "Result: Acc 0.976, F1 0.936 — undershoots RF on tabular data.",
        "Useful temporal upper bound for the DRL Observe study.",
    ])


def slide_drl_mdp(state: DeckState):
    slide = _content_slide(state, "Centralized DRL — MDP formulation",
                           "Sequential IDS as a cost-aware decision process")

    _add_bullets(
        slide,
        Inches(0.6),
        Inches(1.55),
        Inches(7.4),
        Inches(5.5),
        [
            "State sₜ : last-W flow features ⊕ device one-hot ⊕ window fill ratio.",
            "Action aₜ ∈ { Benign, Malicious, Observe }.",
            (1, "Observe defers the decision and consumes one more flow."),
            (1, "min_observe=3 prevents zero-information classification."),
            "Reward rₜ : +1 correct,  −FN if missed malicious,  −FP if false alarm,",
            (1, "−observe_cost per Observe step (default 0.1)."),
            "Episode: ≤ max_steps flows; deterministic 10 000-step test rollout.",
            "Window label = majority over the 10 flows (window_label_mode='majority').",
        ],
        base_size=18,
    )

    # right-hand math/code-style card
    _add_rect(slide, Inches(8.3), Inches(1.55), Inches(4.6), Inches(5.2), GREY_LIGHT)
    _add_text(slide, Inches(8.5), Inches(1.7), Inches(4.3), Inches(0.5),
              "GatewayRewardConfig", size=16, bold=True, color=NAVY)
    _add_text(slide, Inches(8.5), Inches(2.25), Inches(4.3), Inches(3.5),
              ("correct_reward         = +1.0\n"
               "false_positive_penalty =  2.0\n"
               "false_negative_penalty =  2.0\n"
               "observe_cost           =  0.1\n\n"
               "Ablation sweeps:\n"
               "  fp=1, fn=4  → recall-priority\n"
               "  fp=4, fn=1  → false-alarm-priority\n"
               "  obs ∈ {0.05, 0.10, 0.20}"),
              font="Consolas", size=13, color=GREY_DARK)


def slide_drl_implementation(state: DeckState):
    slide = _content_slide(state, "Centralized DRL — implementation",
                           "Gymnasium env + Stable-Baselines3 agents")

    _add_bullets(
        slide,
        Inches(0.6),
        Inches(1.55),
        Inches(7.4),
        Inches(5.5),
        [
            "federated/drl_gateway/env.py — IoTEnv (Gym), Gateway, IoTDevice.",
            (1, "uniform or attack-prob-weighted device sampling"),
            (1, "federated_device_oh_pad for cross-client policy aggregation"),
            "federated/drl_gateway/train.py — SB3 wrappers for DQN / A2C / PPO.",
            "federated/drl_gateway/evaluate.py — deterministic offline rollout,",
            (1, "computes TP/TN/FP/FN, Precision, Recall, F1, FPR,"),
            (1, "and mean Observe-before-decision (cost-aware metric)."),
            "Sweep + long-run scripts in federated/scripts/.",
        ],
        base_size=17,
    )
    _add_rect(slide, Inches(8.3), Inches(1.55), Inches(4.6), Inches(5.2), GREY_LIGHT)
    _add_text(slide, Inches(8.5), Inches(1.7), Inches(4.3), Inches(0.5),
              "Training budget (Kaggle T4)", size=16, bold=True, color=NAVY)
    _add_bullets(
        slide,
        Inches(8.5), Inches(2.25), Inches(4.3), Inches(4.0),
        [
            "DQN: 1 000 000 steps",
            "A2C:   750 000 steps",
            "PPO:   750 000 steps",
            "Reward sweep: 5 × (PPO/DQN/A2C) at 25 K steps",
            "Long run on best reward: 500 K per algo",
        ],
        base_size=15,
    )


def slide_drl_results(state: DeckState):
    slide = _content_slide(state, "Centralized DRL — results",
                           "Sequential IDS on the 10 000-step test rollout")

    _add_table(
        slide,
        Inches(0.5), Inches(1.55), Inches(7.4), Inches(2.2),
        headers=["Algo", "Steps", "Acc", "Prec", "Rec", "F1", "FPR"],
        rows=[
            ["DQN", "1 000 k", "0.906", "0.864", "0.936", "0.899", "0.118"],
            ["A2C", "750 k",   "0.887", "0.858", "0.912", "0.884", "0.135"],
            ["PPO", "750 k",   "0.700", "0.910", "0.568", "0.699", "0.089"],
        ],
        highlight_rows=[0],
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(4.1), Inches(7.4), Inches(3.0),
        [
            "DQN and A2C converge to operational-grade detectors (F1 ≈ 0.88–0.90).",
            "PPO under-trained at 750 k — honest finding, equalize budget in future work.",
            "Action distribution (DQN): Observe ≈ 59 %, Benign ≈ 21 %, Malicious ≈ 20 %",
            (1, "agent learned to use Observe meaningfully before deciding."),
        ],
        base_size=16,
    )
    fig = FIGURES_DIR / "drl_action_distribution.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(8.1), Inches(1.55),
                                 width=Inches(5.0))
    _add_text(slide, Inches(8.1), Inches(5.5), Inches(5.0), Inches(0.4),
              "Source: reports/phase1/centralized_drl/drl_test_metrics.json",
              size=11, color=GREY_MID)


def slide_drl_insights(state: DeckState):
    slide = _content_slide(state, "Centralized DRL — insights",
                           "Why a per-fog DRL agent is not enough")

    _add_bullets(
        slide,
        Inches(0.5), Inches(1.55), Inches(7.0), Inches(5.5),
        [
            "Reward shaping matters:",
            (1, "heavier FN penalty drives recall → ~1.0 on balanced fogs"),
            (1, "heavier FP penalty cannot rescue an imbalanced training pool"),
            "Per-fog non-IID partition (round-robin clients) causes policy collapse:",
            (1, "TP > 0, FP > 0, TN ≈ 0, FN ≈ 0 → always-Malicious policy"),
            (1, "identical failure at 25 k and 500 k steps → partition, not budget"),
            "Conclusion: a centralized DRL agent is a useful upper bound,",
            (1, "but federated aggregation is required for realistic IoT topologies."),
        ],
        base_size=17,
    )
    fig = FIGURES_DIR / "drl_confusion_matrices.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(7.7), Inches(1.55),
                                 width=Inches(5.4))


def slide_hfl_architecture(state: DeckState):
    slide = _content_slide(state, "Hierarchical FL — architecture",
                           "FedAvg at fog and cloud, weighted by client sample count")

    _add_bullets(
        slide,
        Inches(0.5), Inches(1.55), Inches(7.4), Inches(5.5),
        [
            "Local model: tabular MLP 14 → 64 → 32 → 1, sigmoid + BCE.",
            "Client: federated/client/local_trainer.py — 2 local epochs, lr=1e-4.",
            "Aggregation: federated/aggregation/fedavg.py — sqrt-sample weighting.",
            "Orchestration: federated/orchestration/hfl_simulation.py.",
            "Hierarchy: client → fog (FedAvg) → cloud (FedAvg over fogs).",
            "Reproducibility: --seed pins Python / NumPy / PyTorch / CUDA / cuDNN.",
            "Reports: federated/reports/training_loop_*.json + costs block.",
        ],
        base_size=17,
    )
    _add_rect(slide, Inches(8.3), Inches(1.55), Inches(4.6), Inches(5.2), GREY_LIGHT)
    _add_text(slide, Inches(8.5), Inches(1.7), Inches(4.3), Inches(0.5),
              "Why hierarchical?", size=16, bold=True, color=NAVY)
    _add_bullets(
        slide,
        Inches(8.5), Inches(2.25), Inches(4.3), Inches(4.3),
        [
            "Fog absorbs intermittent clients close to the edge.",
            "Cloud sees one aggregated update per fog (less bandwidth).",
            "n_fogs = 1 is a valid simplification used here.",
            "Future work: regional clustering, async aggregation.",
        ],
        base_size=14,
    )


def slide_hfl_partitions(state: DeckState):
    slide = _content_slide(state, "Client partitioning by src_ip",
                           "Three modes simulate increasing realism of IoT non-IID")

    _add_table(
        slide,
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(2.0),
        headers=["Mode", "Clients", "Macro F1", "Weighted F1", "Notes"],
        rows=[
            ["Controlled",      "1", "0.949", "0.949", "≥50 pos & ≥50 neg per client (sanity)"],
            ["Semi-controlled", "2", "0.964", "0.992", "≥10 pos & ≥10 neg per client"],
            ["Realistic",       "8", "0.809", "0.940", "mixed / malicious-only / benign-only IPs"],
        ],
        highlight_rows=[2],
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(4.0), Inches(7.5), Inches(3.0),
        [
            "Macro F1 falls from 0.95 → 0.81 as the partition becomes realistic.",
            "Weighted F1 stays high (0.94) — majority traffic is still correctly classified.",
            "Some devices are entirely benign or entirely malicious by construction.",
            "This is the canonical FedAvg-on-non-IID failure documented in the literature.",
        ],
        base_size=16,
    )
    fig = FIGURES_DIR / "hfl_modes_comparison.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(8.3), Inches(4.0),
                                 width=Inches(4.8))


def slide_fedprox(state: DeckState):
    slide = _content_slide(state, "FedProx ablation",
                           "Client-side proximal regularization, FedAvg at fog & cloud")

    _add_text(
        slide,
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(0.6),
        "L_local(w) = L_supervised(w) + (μ / 2) · ‖ w − w_global ‖²",
        size=22, bold=True, color=NAVY, align=PP_ALIGN.CENTER,
    )

    _add_table(
        slide,
        Inches(0.5), Inches(2.4), Inches(7.4), Inches(2.6),
        headers=["Aggregator", "μ", "Macro F1 (mean)", "Macro F1 (std)"],
        rows=[
            ["FedAvg",  "—",    "0.7557", "0.0759"],
            ["FedProx", "0.001", "0.6559", "0.2147"],
            ["FedProx", "0.01",  "0.5859", "0.3138"],
            ["FedProx", "0.1",   "0.5801", "0.3222"],
            ["FedProx", "1.0",   "0.5956", "0.3008"],
        ],
        highlight_rows=[0],
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(5.3), Inches(7.4), Inches(2.0),
        [
            "On the realistic per-IP partition, no μ value beats FedAvg.",
            "One seed collapses (macro F1 ≈ 0.12) → proximal term anchors a bad global.",
            "Bottleneck is the partition itself, not client drift.",
        ],
        base_size=15,
    )
    fig = FIGURES_DIR / "fedprox_mu_sweep.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(8.1), Inches(2.4),
                                 width=Inches(5.0))


def slide_iot_availability(state: DeckState):
    slide = _content_slide(state, "IoT-realistic partial participation",
                           "FedAvg over the active subset, Bernoulli per round")

    _add_bullets(
        slide,
        Inches(0.5), Inches(1.55), Inches(7.6), Inches(5.5),
        [
            "Each src_ip is mapped to a device profile (round-robin on sorted ids):",
            (1, "always_on  → p ≈ 0.95"),
            (1, "battery_periodic  → p ≈ 0.50–0.70"),
            (1, "sleep_cycled_lpwan  → p ≈ 0.20–0.30"),
            (1, "mobile_intermittent  → p ≈ 0.10–0.20"),
            "Per round: Bernoulli draw + ≥ K active floor (default K=3).",
            "Default: 20 rounds (vs 5) so sparse clients still contribute.",
            "Mean observed participation ≈ 0.50 of slots per round on seed 42.",
        ],
        base_size=16,
    )

    fig = FIGURES_DIR / "iot_availability_comparison.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(8.4), Inches(1.55),
                                 width=Inches(4.7))
    _add_text(slide, Inches(8.4), Inches(6.0), Inches(4.7), Inches(0.4),
              "Mean ± 1σ over seeds {42, 0, 1}.",
              size=11, color=GREY_MID)


def slide_impl_challenges_overview(state: DeckState):
    slide = _content_slide(
        state,
        "Implementation phase — what broke and what we fixed",
        "Lessons from integrating HFL, IoT availability, and federated DRL on Kaggle",
    )
    _add_bullets(
        slide,
        Inches(0.55),
        Inches(1.55),
        Inches(12.2),
        Inches(1.35),
        [
            "Not algorithm failures only — pipeline, reproducibility, and FL/DRL wiring issues.",
            "Each row below is a real blocker we hit before the numbers in §Results were trustworthy.",
            "Fixes are in the repository today (scripts, naming, env padding, study driver).",
        ],
        base_size=17,
    )
    _add_table(
        slide,
        Inches(0.45),
        Inches(2.95),
        Inches(12.4),
        Inches(4.15),
        headers=["Problem encountered", "Solution implemented"],
        rows=[
            [
                "GPU notebook ran an old branch; "
                "``--availability-profile`` / extra rounds ignored",
                "Refresh repo (``git pull``); sanity-check ``run_hfl_training.py --help`` "
                "before long runs",
            ],
            [
                "Per-run JSONs overwrote each other "
                "(same seed, different rounds or K)",
                "Report basenames encode ``_seed``, ``_r``, ``_lm_<model>``, "
                "``_avail_iot_…_k``",
            ],
            [
                "HFL fog clients only used a tiny tabular MLP",
                "Extended FL path: LSTM windows + SB3 DQN / PPO / A2C; "
                "FedAvg on ``policy`` weights",
            ],
            [
                "Sparse IoT availability + few rounds → collapsed macro F1",
                "Default 20 FL rounds for ``iot_realistic``; "
                "Bernoulli + min-active floor (K≥3, tunable)",
            ],
            [
                "Nine ablation runs → nine scattered files",
                "``run_iot_availability_study.py`` → one consolidated "
                "``.json`` + ``.md`` summary",
            ],
            [
                "High variance across seeds (e.g. seed 1 vs 42)",
                "Report mean ± σ over seeds {42, 0, 1}; do not trust a single draw",
            ],
        ],
        font_size=12,
    )


def slide_impl_challenges_drl_fl(state: DeckState):
    slide = _content_slide(
        state,
        "Federated DRL — integration fixes",
        "Making DQN / PPO / A2C compatible with cross-device FedAvg",
    )
    _add_bullets(
        slide,
        Inches(0.55),
        Inches(1.55),
        Inches(6.0),
        Inches(5.6),
        [
            "Problem: gateway ``IoTEnv`` obs size depended on "
            "how many devices were in the pool → policies not aggregatable.",
            "Fix: padded device one-hot (fixed slot per ``src_ip``) "
            "so every client shares the same MLP input dimension.",
            "Problem: FedAvg averages only the online policy; "
            "SB3 target network stayed stale after broadcast.",
            "Fix: after loading the global ``policy.state_dict``, "
            "sync ``q_net_target`` from ``q_net`` (DQN).",
            "Problem: symmetric FP/FN reward under partial participation.",
            "Fix: recall-oriented ``GatewayRewardConfig`` "
            "(FN penalty 4.0 > FP 2.0) for federated runs.",
            "Scope we document: FedAvg on policy weights — "
            "not full replay-buffer / optimizer federation.",
            "Metrics printed are the global policy after aggregation, "
            "evaluated per client (val rollouts), not local checkpoints.",
        ],
        base_size=15,
    )
    _add_rect(slide, Inches(6.85), Inches(1.55), Inches(5.9), Inches(5.6), GREY_LIGHT)
    _add_text(
        slide,
        Inches(7.05),
        Inches(1.75),
        Inches(5.5),
        Inches(0.45),
        "Takeaway for the jury",
        size=20,
        bold=True,
        color=NAVY,
    )
    _add_bullets(
        slide,
        Inches(7.05),
        Inches(2.35),
        Inches(5.5),
        Inches(4.5),
        [
            "Federated DRL here = engineering baseline "
            "(FedAvg on actor), not full FedRL theory.",
            "Compare algorithms with the same rounds, "
            "``--drl-local-timesteps``, and seeds.",
            "RF stays centralized — no weight tensor to average.",
        ],
        base_size=14,
        color=GREY_DARK,
        bullet_char="",
    )


def slide_federated_extensions(state: DeckState):
    slide = _content_slide(
        state,
        "Federated extensions — LSTM and DRL DQN",
        "Same realistic partition (8 clients, FedAvg, seed 42, Kaggle T4)",
    )

    def card(left, top, width, height, title, color, bullets, table_rows):
        _add_rect(slide, left, top, width, height, GREY_LIGHT)
        _add_rect(slide, left, top, Inches(0.15), height, color)
        _add_text(
            slide,
            left + Inches(0.35), top + Inches(0.15),
            width - Inches(0.5), Inches(0.5),
            title, size=20, bold=True, color=NAVY,
        )
        _add_bullets(
            slide,
            left + Inches(0.35), top + Inches(0.7),
            width - Inches(0.55), Inches(1.6),
            bullets, base_size=14,
        )
        _add_table(
            slide,
            left + Inches(0.35), top + Inches(2.4),
            width - Inches(0.7), Inches(2.0),
            headers=["Metric", "Value"],
            rows=table_rows,
            highlight_rows=[1],
            font_size=13,
        )

    card(
        Inches(0.4), Inches(1.55), Inches(6.25), Inches(4.7),
        "Federated supervised LSTM", TEAL,
        [
            "--local-model lstm --seq-len 10 (5 rounds, calibrated default).",
            "Class imbalance via BCE pos_weight; --seq-grad-clip = 0 (no-op on this data).",
            "Phase-4 calibration: rounds inversely correlated with non-IID severity.",
            "FedAvg on the LSTM state_dict at fog & cloud.",
            "GRU mirrors LSTM: same shape contract, ~25 % fewer params, more drift-tolerant.",
        ],
        [
            ["Macro accuracy",    "0.6684"],
            ["Macro F1",          "0.7002"],
            ["Weighted accuracy", "0.5619"],
            ["Weighted F1",       "0.6111"],
        ],
    )
    card(
        Inches(6.85), Inches(1.55), Inches(6.1), Inches(4.7),
        "Federated DRL — DQN (FedAvg on policy)", ACCENT_WARN,
        [
            "--local-model drl_dqn --rounds 3 --drl-local-timesteps 50000",
            "Each client runs SB3 DQN locally; FedAvg averages policy weights.",
            "Target net resynced after each broadcast (DQN engineering fix).",
            "Best weighted F1 of all federated configs: 0.83.",
        ],
        [
            ["Macro accuracy",    "0.7500"],
            ["Macro F1",          "0.7496"],
            ["Weighted accuracy", "0.8286"],
            ["Weighted F1",       "0.8281"],
        ],
    )
    _add_text(
        slide,
        Inches(0.5), Inches(6.4), Inches(12.3), Inches(0.7),
        "Cost of federation: macro F1 drops from centralized 0.90 (DQN) / 0.94 (RF) "
        "to 0.70–0.81 across federated trainers — bounded, defensible, and privacy-preserving.",
        size=13, color=GREY_MID,
    )


def slide_hfl_results(state: DeckState):
    slide = _content_slide(state, "Hierarchical FL — results summary",
                           "Same realistic partition, three local trainers + ablations")

    lstm_macro, lstm_weighted, lstm_note = _seq_row(
        "lstm", "realistic",
        fallback_macro="0.700",
        fallback_weighted="0.611",
        fallback_note="seq trainer, 5 rounds, T=10",
    )
    gru_macro, gru_weighted, gru_note = _seq_row(
        "gru", "realistic",
        fallback_macro="—",
        fallback_weighted="—",
        fallback_note="run pending — Kaggle command in scripts/",
    )

    _add_table(
        slide,
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(4.5),
        headers=["Setting", "Local model", "Macro F1", "Weighted F1", "Notes"],
        rows=[
            ["FedAvg controlled (1)",         "MLP",      "0.949",        "0.949",       "single-client sanity"],
            ["FedAvg semi-controlled (2)",    "MLP",      "0.964",        "0.992",       "fair federated setup"],
            ["FedAvg realistic (8)",          "MLP",      "0.809",        "0.940",       "non-IID headline"],
            ["FedAvg realistic (8)",          "LSTM",     lstm_macro,     lstm_weighted, lstm_note],
            ["FedAvg realistic (8)",          "GRU",      gru_macro,      gru_weighted,  gru_note],
            ["FedAvg realistic (8)",          "DRL DQN",  "0.750",        "0.828",       "policy-weight FedAvg, 50 k × 3"],
            ["FedProx realistic (best μ)",    "MLP",      "0.586 ± 0.31", "0.657",       "does not beat FedAvg"],
            ["FedAvg realistic + IoT avail.", "MLP",      "0.688 ± 0.17", "0.699",       "partial participation"],
        ],
        highlight_rows=[2, 3, 4, 5],
        font_size=12,
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(5.95), Inches(12.3), Inches(1.3),
        [
            "MLP is the strongest supervised federated trainer; LSTM hurt by per-device sequence batching.",
            "DRL DQN: best weighted F1 (0.83) — closes most of the cost-aware-vs-static gap on majority traffic.",
            "All rows share the realistic per-IP partition (8 clients), seed 42, FedAvg at fog & cloud.",
        ],
        base_size=14,
    )


def slide_headline_compare(state: DeckState):
    slide = _content_slide(state, "Headline comparison",
                           "Same TON-IoT data, six configurations, seed = 42")
    _add_table(
        slide,
        Inches(0.4), Inches(1.55), Inches(12.5), Inches(2.7),
        headers=["Aspect", "RF (cen.)", "LSTM (cen.)", "DRL DQN (cen.)",
                 "HFL MLP", "HFL LSTM", "HFL DRL DQN"],
        rows=[
            ["Accuracy / macro acc",    "0.995", "0.976", "0.906", "0.787", "0.668", "0.750"],
            ["F1 (binary / macro)",     "0.996", "0.936", "0.899", "0.809", "0.700", "0.750"],
            ["Weighted F1",             "—",     "—",     "—",     "0.940", "0.611", "0.828"],
            ["FPR",                     "0.009", "—",     "0.118", "—",     "—",     "—"    ],
            ["Privacy preserving",      "No",    "No",    "No",    "Yes",   "Yes",   "Yes"  ],
            ["Sequential / cost-aware", "No",    "part.", "Yes",   "No",    "part.", "Yes"  ],
        ],
        highlight_rows=[1, 2],
        font_size=12,
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(4.5), Inches(12.3), Inches(2.5),
        [
            "Centralized RF wins the single static metric (F1 0.996).",
            "HFL MLP keeps weighted F1 at 0.94 with privacy preserved — cost of federation is borne by macro F1 (0.81).",
            "HFL DRL DQN is the only privacy-preserving + cost-aware configuration: weighted F1 0.83, macro F1 0.75.",
            "All federated rows: realistic per-IP non-IID partition, 8 clients, FedAvg, seed 42.",
        ],
        base_size=14,
    )
    fig = FIGURES_DIR / "headline_comparison.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(9.6), Inches(4.5),
                                 width=Inches(3.6))


def slide_per_class(state: DeckState):
    slide = _content_slide(state, "Per-attack recall — Random Forest deep dive",
                           "Aggregate 0.996 F1 hides class-imbalance behaviour")
    _add_table(
        slide,
        Inches(0.5), Inches(1.55), Inches(6.8), Inches(4.5),
        headers=["Attack type", "# test", "Recall"],
        rows=[
            ["scanning",   "982",   "1.000"],
            ["password",   "3157",  "0.999"],
            ["injection",  "3877",  "0.998"],
            ["ddos",       "2546",  "0.998"],
            ["xss",        "1724",  "0.997"],
            ["dos",        "1326",  "0.996"],
            ["backdoor",   "365",   "0.992"],
            ["mitm",       "223",   "0.951"],
            ["ransomware", "85",    "0.929"],
        ],
        highlight_rows=[7, 8],
    )
    _add_bullets(
        slide,
        Inches(7.5), Inches(1.55), Inches(5.4), Inches(5.5),
        [
            "High-volume classes are essentially saturated.",
            "Rare classes (mitm, ransomware, backdoor) take a measurable recall hit.",
            "Benign specificity = 0.9914 (FPR = 0.0086, 42 false alarms / 4 888).",
            "Operationally: the headline 0.99 F1 must be disclosed alongside minority recall.",
        ],
        base_size=15,
    )
    fig = FIGURES_DIR / "per_class_recall_RF.png"
    if fig.exists():
        slide.shapes.add_picture(str(fig), Inches(7.5), Inches(4.6),
                                 width=Inches(5.4))


def slide_limitations(state: DeckState):
    slide = _content_slide(state, "Limitations — to disclose explicitly")
    _add_bullets(
        slide,
        Inches(0.6), Inches(1.55), Inches(12.0), Inches(5.5),
        [
            "DRL F1 (~0.90) below RF (~0.99) — different objective, cost-aware policy with Observe.",
            "HFL macro F1 drops to ~0.81 on realistic non-IID (canonical FedAvg failure).",
            "FedProx does not improve over FedAvg here:",
            (1, "the bottleneck is the per-IP partition, not client drift"),
            (1, "partition-aware methods (FedMADE, FLEKD, clustering) are left as future work"),
            "PPO under-trained at 750 k steps — not directly comparable to DQN at 1 M.",
            "Rare-attack recall: mitm 0.95, ransomware 0.93 — minority-class story.",
            "Single TON-IoT snapshot — no temporal drift or unseen-family evaluation.",
            "Federated DRL (FedAvg on policy) is a simplified baseline — not full FedRL theory.",
        ],
        base_size=16,
    )


def slide_future_work(state: DeckState):
    slide = _content_slide(state, "Future work")
    _add_bullets(
        slide,
        Inches(0.6), Inches(1.55), Inches(12.0), Inches(5.5),
        [
            "Partition-aware aggregation: clustered FL, FedMADE-style dynamic weighting.",
            "Knowledge-distillation aggregation (FLEKD) to bridge benign-only and malicious-only clients.",
            "DRL-assisted client selection — pick informative clients each round.",
            "Stronger FedRL: aggregate critics / replay-aware schemes, async participation.",
            "Equalize training budget across DQN / A2C / PPO and re-evaluate.",
            "Temporal drift study — re-run on rolling TON-IoT splits and an unseen attack family.",
            "Stretch security objective: secure aggregation / differential privacy.",
        ],
        base_size=18,
    )


def slide_conclusion(state: DeckState):
    slide = _content_slide(state, "Conclusion")
    _add_bullets(
        slide,
        Inches(0.6), Inches(1.55), Inches(12.0), Inches(5.5),
        [
            "Delivered two independently measurable tracks on the same TON-IoT data:",
            (1, "centralized DRL IDS — sequential, cost-aware, with an Observe action"),
            (1, "hierarchical FL — FedAvg + FedProx + IoT-style partial participation"),
            (1, "federated DRL — DQN / PPO / A2C with FedAvg on policy weights (realistic cohort)"),
            "Reproduced and surfaced the canonical non-IID failure mode of FedAvg and FedProx.",
            "Built a bit-reproducible pipeline: seeded runs, traceable JSON names, consolidated study scripts.",
            "Documented implementation pitfalls (stale runs, overwrites, obs padding) and fixes.",
        ],
        base_size=18,
    )


def slide_thanks(state: DeckState):
    state.page += 1
    slide = state.blank()
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, SLIDE_H, NAVY)
    _add_text(
        slide,
        Inches(0.7), Inches(2.7), Inches(12), Inches(1.5),
        "Thank you",
        size=72, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )
    _add_text(
        slide,
        Inches(0.7), Inches(4.2), Inches(12), Inches(0.8),
        "Questions?",
        size=32, color=TEAL, align=PP_ALIGN.CENTER,
    )
    _add_text(
        slide,
        Inches(0.7), Inches(5.5), Inches(12), Inches(0.5),
        "Code & reports:  github.com/<user>/SEC_DT_MALWARE_DETECTION",
        size=16, color=GREY_LIGHT, align=PP_ALIGN.CENTER,
    )


# --- Backup slides ---------------------------------------------------------


def slide_backup_reward_sweep(state: DeckState):
    state.section = "Backup"
    slide = _content_slide(state, "Backup — DRL reward shaping sweep",
                           "5 reward configs × {PPO, DQN, A2C} on 2 fogs")
    _add_table(
        slide,
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(2.5),
        headers=["Idx", "FP pen.", "FN pen.", "Observe cost", "Intent"],
        rows=[
            ["i0", "2.0", "2.0", "0.10", "Symmetric baseline"],
            ["i1", "1.0", "4.0", "0.10", "Recall-prioritizing"],
            ["i2", "4.0", "1.0", "0.10", "False-alarm-avoiding"],
            ["i3", "1.0", "4.0", "0.20", "Recall + faster decisions"],
            ["i4", "1.0", "4.0", "0.05", "Recall + cheap Observe"],
        ],
        highlight_rows=[1, 3, 4],
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(4.5), Inches(12.0), Inches(2.5),
        [
            "Heavier FN (i1, i3, i4) reliably drives recall to ~1.0 on balanced fogs.",
            "Heavier FP (i2) does not rescue an imbalanced training pool.",
            "Configs i3 and i4 reach F1 ≈ 1.0 on fog 0 across all three algorithms.",
            "Final long run uses fp=1, fn=4, obs=0.1 (i1).",
        ],
        base_size=15,
    )


def slide_backup_fedprox_seeds(state: DeckState):
    slide = _content_slide(state, "Backup — FedProx per-seed Macro F1",
                           "Variance story: one seed collapses under FedProx")
    _add_table(
        slide,
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(2.5),
        headers=["Seed", "FedAvg", "μ=0.001", "μ=0.01", "μ=0.1", "μ=1.0"],
        rows=[
            ["42", "0.8086", "0.8052", "0.8053", "0.8057", "0.8064"],
            ["0",  "0.8102", "0.8102", "0.8102", "0.8102", "0.8102"],
            ["1",  "0.6484", "0.3523", "0.1421", "0.1245", "0.1701"],
        ],
        highlight_rows=[2],
    )
    _add_bullets(
        slide,
        Inches(0.5), Inches(4.5), Inches(12.0), Inches(2.5),
        [
            "Two seeds reach a 'good' basin → FedProx neither helps nor hurts (gap < 0.005).",
            "Seed 1 lands in a degenerate basin → FedProx anchors clients to a bad global.",
            "Predicted failure mode of the FedProx formulation: proximal term over-regularizes.",
            "Mean macro F1 drops 0.756 → 0.586; std roughly quadruples.",
        ],
        base_size=15,
    )


def slide_backup_costs(state: DeckState):
    slide = _content_slide(state, "Backup — Communication & system cost",
                           "Realistic mode, 8 clients, 5 rounds, pickle payload")
    _add_bullets(
        slide,
        Inches(0.6), Inches(1.55), Inches(12.0), Inches(5.5),
        [
            "Per round (≈ 142 KB total):",
            (1, "client → fog: 8 × 14.2 KB ≈ 113.7 KB"),
            (1, "fog → cloud: ≈ 14.2 KB"),
            (1, "cloud → client broadcast: ≈ 14.2 KB"),
            "Full training (5 rounds) ≈ 710 KB total payload.",
            "Wall time ≈ 16 s on Kaggle T4 GPU; speedup over CPU is modest (tiny MLP).",
            "All measurements are written to the 'costs' block in each JSON report.",
        ],
        base_size=18,
    )


# --- Deck assembly ---------------------------------------------------------


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    state = DeckState(prs=prs)

    builders = [
        ("Front matter",       title_slide),
        ("Front matter",       outline_slide),
        ("1. Context",         lambda s: section_divider(s, "1", "Context & motivation",
                                                         "Why IoT malware detection needs more than a static classifier.")),
        ("1. Context",         slide_context),
        ("1. Context",         slide_contributions),
        ("2. Architecture",    lambda s: section_divider(s, "2", "System architecture",
                                                         "Client → Fog → Cloud, two complementary tracks.")),
        ("2. Architecture",    slide_architecture),
        ("2. Architecture",    slide_dataset),
        ("3. Baselines",       lambda s: section_divider(s, "3", "Implementation — Baselines",
                                                         "Random Forest and LSTM as static reference detectors.")),
        ("3. Baselines",       slide_baselines_overview),
        ("4. DRL",             lambda s: section_divider(s, "4", "Implementation — Centralized DRL",
                                                         "Sequential IDS as a cost-aware MDP.")),
        ("4. DRL",             slide_drl_mdp),
        ("4. DRL",             slide_drl_implementation),
        ("4. DRL",             slide_drl_results),
        ("4. DRL",             slide_drl_insights),
        ("5. HFL",             lambda s: section_divider(s, "5", "Implementation — Hierarchical FL",
                                                         "FedAvg, FedProx, and IoT-style availability.")),
        ("5. HFL",             slide_hfl_architecture),
        ("5. HFL",             slide_hfl_partitions),
        ("5. HFL",             slide_fedprox),
        ("5. HFL",             slide_iot_availability),
        ("5. HFL",             slide_federated_extensions),
        ("5. HFL",             slide_hfl_results),
        ("6. Challenges",      lambda s: section_divider(
            s,
            "6",
            "Implementation challenges",
            "Problems during build-out and how we solved them.",
        )),
        ("6. Challenges",      slide_impl_challenges_overview),
        ("6. Challenges",      slide_impl_challenges_drl_fl),
        ("7. Results",         lambda s: section_divider(s, "7", "Results & discussion",
                                                         "Honest comparison across paradigms.")),
        ("7. Results",         slide_headline_compare),
        ("7. Results",         slide_per_class),
        ("8. Wrap-up",         lambda s: section_divider(s, "8", "Limitations & future work",
                                                         "What we did not solve, and what comes next.")),
        ("8. Wrap-up",         slide_limitations),
        ("8. Wrap-up",         slide_future_work),
        ("8. Wrap-up",         slide_conclusion),
        ("Q&A",                slide_thanks),
        ("Backup",             slide_backup_reward_sweep),
        ("Backup",             slide_backup_fedprox_seeds),
        ("Backup",             slide_backup_costs),
    ]

    state.total = len(builders)
    for section, build in builders:
        if section not in ("Front matter", "Q&A") and not section.endswith(("Architecture",
                                                                              "Baselines",
                                                                              "DRL",
                                                                              "HFL",
                                                                              "Results",
                                                                              "Wrap-up",
                                                                              "Context",
                                                                              "Backup")):
            pass
        state.section = section
        build(state)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_FILE)
    return OUTPUT_FILE


def main() -> int:
    out = build_deck()
    rel = out.relative_to(REPO_ROOT)
    print(f"[make_presentation] wrote {rel} ({out.stat().st_size / 1024:.1f} KB)")
    missing = [
        name for name in (
            "drl_action_distribution.png",
            "drl_confusion_matrices.png",
            "hfl_modes_comparison.png",
            "fedprox_mu_sweep.png",
            "iot_availability_comparison.png",
            "headline_comparison.png",
            "per_class_recall_RF.png",
        ) if not (FIGURES_DIR / name).exists()
    ]
    if missing:
        print("[make_presentation] warning — missing figures:", ", ".join(missing))
        print("                    rerun `python federated/scripts/make_figures.py` first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
