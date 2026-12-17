"""Reproduce the figures of the MAKE manuscript on direct weight editing versus transfer learning.

Figure 1 is the study workflow. Figures 2-5 are computed from the archived per-ECG predictions and
result tables of the two locked experiments. Figure 6 (age-bias correction and sex subgroups) is
produced by analysis/reviewer_analyses.py.

Usage (from any directory):
    python make_figures.py              # all figures
    python make_figures.py --only 1 3   # selected figures
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.lines
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FIGURES = HERE / "figures"
WT = PROJECT / "weight_target_20pct"        # Experiment B (agent, physics and transfer candidates)
WA = PROJECT / "weight_audit_2026-11-19"    # Experiment A (rule-based edits)
METADATA = PROJECT / "outputs" / "cohort_metadata.csv"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "savefig.dpi": 300,
})


# ---------------------------------------------------------------------------
# Figure 1: methodology flowchart
# ---------------------------------------------------------------------------

FIG1_WIDTH_IN = 6.7
UNIT_IN = FIG1_WIDTH_IN / 100.0          # the drawing uses 100 horizontal units
PT_PER_UNIT = UNIT_IN * 72.0
MAX_WORDS_PER_BOX = 7
BOX_FONT_PT = 7.0
TEXT_PAD_PT = 2.4

PALETTE = {
    "data": "#2F6DB5",
    "dev": "#6A4C9C",
    "sealed": "#5F6368",
    "model": "#37474F",
    "edit": "#C0601A",
    "transfer": "#2E7D32",
    "eval": "#00796B",
    "line": "#454545",
    "phase": "#555555",
}
DASHED = (0, (2.6, 1.6))
BOX_STYLES = {
    "data": dict(edge=PALETTE["data"], face="white"),
    "exclusion": dict(edge=PALETTE["sealed"], face="white", ls=DASHED),
    "dev": dict(edge=PALETTE["dev"], face="#F1ECF8"),
    "sealed": dict(edge=PALETTE["sealed"], face="#E9EAEC"),
    "model": dict(edge=PALETTE["model"], face="white"),
    "edit": dict(edge=PALETTE["edit"], face="white"),
    "agent": dict(edge=PALETTE["edit"], face="#FBE1C8", lw=1.5, weight="bold"),
    "control": dict(edge=PALETTE["edit"], face="white", ls=DASHED),
    "transfer": dict(edge=PALETTE["transfer"], face="white"),
    "fusion": dict(edge=PALETTE["transfer"], face="#DCEFDC", lw=1.3),
    "alt": dict(edge=PALETTE["transfer"], face="white", ls=DASHED),
    "select": dict(edge=PALETTE["dev"], face="#F1ECF8"),
    "eval": dict(edge=PALETTE["eval"], face="white"),
    "score": dict(edge=PALETTE["eval"], face="#DDF1EE", lw=1.3),
}

_TEXT_TO_PATH = TextToPath()


@dataclass
class FlowBox:
    key: str
    cx: float
    cy: float
    w: float
    h: float
    label: str
    style: str

    @property
    def left(self) -> float:
        return self.cx - self.w / 2

    @property
    def right(self) -> float:
        return self.cx + self.w / 2

    @property
    def top(self) -> float:
        return self.cy + self.h / 2

    @property
    def bottom(self) -> float:
        return self.cy - self.h / 2


def word_count(label: str) -> int:
    """Count words; tokens made only of symbols (for example an en dash) are not words."""
    return sum(1 for token in label.split() if any(ch.isalnum() for ch in token))


def text_width_pt(line: str, size: float, weight: str = "normal") -> float:
    prop = FontProperties(family="sans-serif", size=size, weight=weight)
    width, _, _ = _TEXT_TO_PATH.get_text_width_height_descent(line, prop, ismath=False)
    return width


def wrap_balanced(label: str, max_width_pt: float, size: float, weight: str = "normal") -> str:
    """Wrap a label into the fewest lines that fit, then balance the line lengths."""
    words = label.split()
    lines, current = [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and text_width_pt(trial, size, weight) > max_width_pt:
            lines.append(current)
            current = word
        else:
            current = trial
    lines.append(current)
    if len(lines) == 1:
        return lines[0]
    best_lines = lines
    best_width = max(text_width_pt(line, size, weight) for line in lines)
    for cuts in combinations(range(1, len(words)), len(lines) - 1):
        bounds = (0, *cuts, len(words))
        trial_lines = [" ".join(words[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
        width = max(text_width_pt(line, size, weight) for line in trial_lines)
        if width <= max_width_pt and width < best_width - 1e-6:
            best_lines, best_width = trial_lines, width
    return "\n".join(best_lines)


def draw_box(ax, box: FlowBox):
    style = BOX_STYLES[box.style]
    patch = FancyBboxPatch(
        (box.left, box.bottom), box.w, box.h,
        boxstyle=f"round,pad=0,rounding_size={min(0.9, box.h / 4):.2f}",
        facecolor=style["face"], edgecolor=style["edge"],
        linewidth=style.get("lw", 0.8), linestyle=style.get("ls", "solid"), zorder=3,
    )
    ax.add_patch(patch)
    weight = style.get("weight", "normal")
    if "\n" in box.label:          # an explicit line break overrides automatic wrapping
        wrapped = box.label
    else:
        wrapped = wrap_balanced(box.label, box.w * PT_PER_UNIT - 2 * TEXT_PAD_PT, BOX_FONT_PT, weight)
    label = ax.text(
        box.cx, box.cy, wrapped, ha="center", va="center", fontsize=BOX_FONT_PT,
        fontweight=weight, linespacing=1.1, color="#1A1A1A", zorder=4,
    )
    return patch, label


def connector(ax, points, color=PALETTE["line"], lw=0.75, dashed=False, arrow=True, zorder=2):
    """Draw an orthogonal polyline; the last segment ends in an arrowhead at the target edge."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=color, lw=lw, linestyle=DASHED if dashed else "solid",
            solid_joinstyle="miter", dash_joinstyle="miter", solid_capstyle="butt", zorder=zorder)
    if arrow:
        (x1, y1), (x2, y2) = points[-2], points[-1]
        length = float(np.hypot(x2 - x1, y2 - y1))
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        tail = (x2 - ux * min(1.0, length), y2 - uy * min(1.0, length))
        ax.annotate(
            "", xy=(x2, y2), xytext=tail, zorder=zorder,
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.26", mutation_scale=7,
                            color=color, lw=lw, shrinkA=0, shrinkB=0),
        )


def phase_band(ax, top, bottom, label, color):
    ax.add_patch(Rectangle((0.6, bottom), 98.8, top - bottom, facecolor=color, alpha=0.06,
                           edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.6, bottom), 4.2, top - bottom, facecolor=color, edgecolor="none", zorder=1))
    ax.text(2.7, (top + bottom) / 2, label, rotation=90, ha="center", va="center", color="white",
            fontsize=7.2, fontweight="bold", zorder=2)


def container(ax, x0, x1, top, bottom, color, title, title_y):
    for face, edge, alpha in [(color, "none", 0.09), ("none", color, 1.0)]:
        ax.add_patch(FancyBboxPatch(
            (x0, bottom), x1 - x0, top - bottom, boxstyle="round,pad=0,rounding_size=1.2",
            facecolor=face, edgecolor=edge, alpha=alpha, linewidth=0.9, zorder=1,
        ))
    ax.text((x0 + x1) / 2, title_y, title, ha="center", va="center", fontsize=7.4,
            fontweight="bold", color=color, zorder=4)


def check_flowchart_counts() -> None:
    """Confirm the counts printed in Figure 1 against the analysis files."""
    meta = pd.read_csv(METADATA)
    folds = {
        "training": meta[meta.strat_fold <= 8],
        "development": meta[meta.strat_fold == 9],
        "test": meta[meta.strat_fold == 10],
    }
    expected = {"training": 17090, "development": 2132, "test": 2151}
    for name, frame in folds.items():
        assert len(frame) == expected[name], (name, len(frame))
    assert len(meta) == 21373 and meta.patient_id.nunique() == 18495
    external = {"ludb": 195, "chapman": 10103, "sami": 1620}
    for name, n in external.items():
        assert len(pd.read_csv(WT / f"{name}_predictions.csv")) == n, name


def figure1_study_design(out_path: Path | None = None, verify_counts: bool = True,
                         strict: bool = True) -> Path:
    """Methodology flowchart; every box holds at most seven words and is checked for fit."""
    if verify_counts:
        check_flowchart_counts()
    out_path = out_path or FIGURES / "Figure1_study_design.png"

    chain_x = np.linspace(16.5, 83.5, 4)      # four equally spaced columns, boxes 18 units wide
    chain_w = 18.0
    bus_x = 96.0
    line = dict(color=PALETTE["line"], lw=0.75, zorder=2)
    boxes: list[FlowBox] = []

    def add(key, cx, cy, w, h, label, style):
        boxes.append(FlowBox(key, cx, cy, w, h, label, style))
        return boxes[-1]

    # --- Phase 1: data, preprocessing and partition -------------------------------------------
    pre = [
        add("pre_supplied", 15.75, -8.2, 15.0, 4.4, "Supplied network: 100 Hz, 12 × 1000", "data"),
        add("pre_transfer", 15.75, -13.6, 15.0, 4.4, "Transfer: 400 Hz, 4,096 samples", "data"),
    ]
    p1 = add("ptbxl", 38.5, -3.6, 24, 4.6, "PTB-XL v1.0.3:\n21,799 ECGs, 18,869 patients", "data")
    exc = add("excluded", 61.75, -9.3, 15.5, 4.4, "Excluded 426 ECGs: age missing or <18", "exclusion")
    p2 = add("adults", 38.5, -15.0, 24, 4.6, "Adults 18–89 years:\n21,373 ECGs, 18,495 patients", "data")
    f1 = add("folds18", 16.5, -23.0, 18, 4.6, "Folds 1–8: training,\n17,090 ECGs", "data")
    f2 = add("fold9", 38.5, -23.0, 18, 4.6, "Fold 9: development,\n2,132 ECGs", "dev")
    f3 = add("fold10", 60.5, -23.0, 18, 4.6, "Fold 10: internal test,\n2,151 ECGs", "sealed")
    scr = add("screen", 31.0, -31.0, 13.5, 4.6, "Screening subset: 1,363 ECGs", "dev")
    conf = add("confirm", 46.0, -31.0, 13.5, 4.6, "Confirmation subset: 769 ECGs", "dev")
    for key, cy, label in [("ludb", -10.6, "LUDB: 195 of 200 ECGs"),
                           ("chapman", -18.6, "Chapman–Shaoxing: 10,103 of 10,247 ECGs"),
                           ("sami", -26.6, "SaMi-Trop (Chagas): 1,620 of 1,631 ECGs")]:
        add(key, 82.5, cy, 18, 4.6, label, "sealed")

    # --- Phase 2: supplied network -----------------------------------------------------------
    model_y = -41.6
    model_labels = [
        "Trained on folds 1–8\nwith L1 loss",
        "ResNet-1D: 8,737,921 trainable parameters",
        "Early stopping on fold-9 MAE",
        "Epoch-17 checkpoint: the supplied network",
    ]
    model = [add(f"model{i}", x, model_y, chain_w, 4.6, label, "model")
             for i, (x, label) in enumerate(zip(chain_x, model_labels))]

    # --- Phase 3: candidate development (two arms) -------------------------------------------
    arm_top, arm_bottom = -49.4, -89.4
    row_y = [-61.0, -67.2, -73.4, -79.6, -85.8]
    col_a, col_b, col_c, col_d = 18.0, 38.0, 61.0, 82.0
    arm_h = 4.4
    exp_a = [
        "Checkpoint interpolation: 75/25 and 50/50",
        "Gain-preserving 75/25 interpolation",
        "Late-filter gain capping,\nstages 3–4",
        "Late-filter stabilization, stages 3–4",
        "Sign repair of nine readout weights",
    ]
    for i, label in enumerate(exp_a):
        add(f"a{i}", col_a, row_y[i], 18.5, arm_h, label, "edit")
    exp_b = [
        ("GPT-6.2 Astra diagnostic edit: 16 weights", "agent"),
        ("Limb-lead projection: 5,760 kernel values", "edit"),
        ("Three closed-form readout refits", "edit"),
        ("Sham edit and 199 permutation controls", "control"),
        ("Channel-permutation and wrong-lead-order controls", "control"),
    ]
    for i, (label, style) in enumerate(exp_b):
        add(f"b{i}", col_b, row_y[i], 18.5, arm_h, label, style)
    encoders = [
        "Supplied and donor ResNet features",
        "CODE age model\nat 400 Hz",
        "Beat-Age encoder, UK Biobank beats",
        "ECGFounder stage and head outputs",
        "Engineered waveform morphology features",
    ]
    enc_boxes = [add(f"c{i}", col_c, row_y[i], 16.5, arm_h, label, "transfer")
                 for i, label in enumerate(encoders)]
    heads = [
        ("Standardize, clip, PCA per block", "transfer"),
        ("Robust ridge, residual MLP, CatBoost heads", "transfer"),
        ("Equal-weight fusion of four heads", "fusion"),
        ("Single-encoder probes and kernel readout", "alt"),
        ("End-to-end fine-tuning of three encoders", "alt"),
    ]
    head_boxes = [add(f"d{i}", col_d, row_y[i], 18.5, arm_h, label, style)
                  for i, (label, style) in enumerate(heads)]

    # --- Phase 4: locked selection -----------------------------------------------------------
    select_y = -96.0
    select_labels = [
        "Rank candidates by screening-subset MAE",
        "Check error on confirmation subset",
        "SHA-256 locks:\nA 08:07, B 11:22 UTC",
        "Freeze selected and compact models",
    ]
    select = [add(f"s{i}", x, select_y, chain_w, 4.4, label, "select")
              for i, (x, label) in enumerate(zip(chain_x, select_labels))]

    # --- Phase 5: final evaluation -----------------------------------------------------------
    eval_y, analysis_y = -105.4, -113.6
    outcome_labels = [
        ("Compare with prespecified ≥20% target", "eval"),
        ("Relative reduction versus supplied network", "eval"),
        ("MAE and paired bootstrap 95% CI", "eval"),
        ("Score fold 10 and three external cohorts", "score"),
    ]
    outcome = [add(f"e{i}", x, eval_y, chain_w, 4.4, label, style)
               for i, (x, (label, style)) in enumerate(zip(chain_x, outcome_labels))]
    analysis_labels = [
        "MAE in seven age bands",
        "Age-bias correction; sex-subgroup error",
        "Integrated-gradient attributions by age",
        "Duplicate-waveform fingerprint check",
    ]
    analyses = [add(f"g{i}", x, analysis_y, chain_w, 4.4, label, "eval")
                for i, (x, label) in enumerate(zip(chain_x, analysis_labels))]

    # --- Canvas, phases and containers -------------------------------------------------------
    y_bottom = -122.0
    fig = plt.figure(figsize=(FIG1_WIDTH_IN, -y_bottom * UNIT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(y_bottom, 0)
    ax.axis("off")

    phase_band(ax, -0.2, -34.4, "Data", PALETTE["data"])
    phase_band(ax, -37.2, -46.0, "Model", PALETTE["model"])
    phase_band(ax, -47.0, -90.4, "Candidate development", PALETTE["phase"])
    phase_band(ax, -91.6, -100.4, "Selection", PALETTE["dev"])
    phase_band(ax, -101.4, -117.8, "Evaluation", PALETTE["eval"])

    titles = {
        "pre": "Preprocessing",
        "ext": "External test cohorts",
        "arm1": "Arm 1: direct weight edits, no gradients",
        "arm2": "Arm 2: transfer-learning comparators",
    }
    container(ax, 7.5, 24.0, -0.8, -16.6, PALETTE["data"], titles["pre"], -3.3)
    container(ax, 72.5, 92.5, -0.8, -29.8, PALETTE["sealed"], titles["ext"], -3.6)
    container(ax, 7.5, 48.5, arm_top, arm_bottom, PALETTE["edit"], titles["arm1"], -51.6)
    container(ax, 51.5, 92.5, arm_top, arm_bottom, PALETTE["transfer"], titles["arm2"], -51.6)
    sub_headers = [
        (col_a, "Experiment A:\nrule-based edits", PALETTE["edit"]),
        (col_b, "Experiment B:\nagent and physics edits", PALETTE["edit"]),
        (col_c, "Frozen encoders:\nsix representation blocks", PALETTE["transfer"]),
        (col_d, "Prediction heads:\nfitted on folds 1–8", PALETTE["transfer"]),
    ]
    sub_header_texts = []
    for x, label, color in sub_headers:
        sub_header_texts.append(ax.text(x, -55.7, label, ha="center", va="center", fontsize=6.6,
                                        fontweight="bold", color=color, linespacing=1.05, zorder=4))

    drawn = {box.key: draw_box(ax, box) for box in boxes}

    # --- Connectors --------------------------------------------------------------------------
    connector(ax, [(p1.cx, p1.bottom), (p2.cx, p2.top)])
    connector(ax, [(p1.cx, exc.cy), (exc.left, exc.cy)])
    connector(ax, [(24.0, p2.cy), (p2.left, p2.cy)])
    split_y = -18.8
    ax.plot([f1.cx, f3.cx], [split_y, split_y], **line)
    ax.plot([p2.cx, p2.cx], [p2.bottom, split_y], **line)
    for box in (f1, f2, f3):
        connector(ax, [(box.cx, split_y), (box.cx, box.top)])
    sub_y = -27.0
    ax.plot([f2.cx, f2.cx], [f2.bottom, sub_y], **line)
    ax.plot([scr.cx, conf.cx], [sub_y, sub_y], **line)
    for box in (scr, conf):
        connector(ax, [(box.cx, sub_y), (box.cx, box.top)])

    # Held-out path: fold 10 and the external cohorts are scored only after each lock.
    bus_y = -35.8
    sealed = PALETTE["sealed"]
    connector(ax, [(f3.cx, f3.bottom), (f3.cx, bus_y), (bus_x, bus_y), (bus_x, outcome[3].cy),
                   (outcome[3].right, outcome[3].cy)], color=sealed, dashed=True)
    connector(ax, [(82.5, -29.8), (82.5, bus_y)], color=sealed, dashed=True, arrow=False)
    bus_label = "Held-out test data: scored after locking"
    ax.text(bus_x + 2.2, -67.0, bus_label, rotation=90, ha="center", va="center", fontsize=6.4,
            style="italic", color=sealed, zorder=4)

    # Training folds -> supplied network; model chain.
    connector(ax, [(f1.cx, f1.bottom), (model[0].cx, model[0].top)])
    for left, right in zip(model[:-1], model[1:]):
        connector(ax, [(left.right, model_y), (right.left, model_y)])

    # Supplied checkpoint -> both arms.
    fan_y = -47.6
    connector(ax, [(model[3].cx, model[3].bottom), (model[3].cx, arm_top)])
    ax.plot([28.0, model[3].cx], [fan_y, fan_y], **line)
    connector(ax, [(28.0, fan_y), (28.0, arm_top)])

    # Encoders -> PCA -> heads -> fusion.
    collector_x = (enc_boxes[0].right + head_boxes[0].left) / 2
    connector(ax, [(enc_boxes[0].right, row_y[0]), (head_boxes[0].left, row_y[0])])
    ax.plot([collector_x, collector_x], [row_y[0], row_y[4]], **line)
    for box in enc_boxes[1:]:
        ax.plot([box.right, collector_x], [box.cy, box.cy], **line)
    for upper, lower in zip(head_boxes[:2], head_boxes[1:3]):
        connector(ax, [(upper.cx, upper.bottom), (lower.cx, lower.top)])

    # Both arms -> ranking; selection chain.
    merge_y = -91.0
    for x in (28.0, 72.0):
        ax.plot([x, x], [arm_bottom, merge_y], **line)
    ax.plot([select[0].cx, 72.0], [merge_y, merge_y], **line)
    connector(ax, [(select[0].cx, merge_y), (select[0].cx, select[0].top)])
    for left, right in zip(select[:-1], select[1:]):
        connector(ax, [(left.right, select_y), (right.left, select_y)])

    # Locked models -> scoring -> outcomes (right to left) and secondary analyses.
    connector(ax, [(select[3].cx, select[3].bottom), (outcome[3].cx, outcome[3].top)])
    for right, left in zip(outcome[:0:-1], outcome[-2::-1]):
        connector(ax, [(right.left, eval_y), (left.right, eval_y)])
    analysis_bar_y = -109.5
    ax.plot([outcome[3].cx, outcome[3].cx], [outcome[3].bottom, analysis_bar_y], **line)
    ax.plot([analyses[0].cx, analyses[3].cx], [analysis_bar_y, analysis_bar_y], **line)
    for box in analyses:
        connector(ax, [(box.cx, analysis_bar_y), (box.cx, box.top)])

    # --- Legend ------------------------------------------------------------------------------
    legend_y = -120.0
    legend_items = ["Held-out test data path", "Control or alternative candidate",
                    "Edit designed by GPT-6.2 Astra"]
    ax.plot([8.0, 13.0], [legend_y, legend_y], color=sealed, lw=0.75, linestyle=DASHED)
    ax.text(14.0, legend_y, legend_items[0], va="center", fontsize=6.6)
    for x, label, style in [(38.0, legend_items[1], BOX_STYLES["control"]),
                            (68.0, legend_items[2], BOX_STYLES["agent"])]:
        ax.add_patch(FancyBboxPatch(
            (x, legend_y - 1.1), 4.0, 2.2, boxstyle="round,pad=0,rounding_size=0.5",
            facecolor=style["face"], edgecolor=style["edge"], linewidth=style.get("lw", 0.8),
            linestyle=style.get("ls", "solid"),
        ))
        ax.text(x + 5.0, legend_y, label, va="center", fontsize=6.6)

    # --- Checks: word limit, text inside boxes, no overlaps ----------------------------------
    problems = []
    all_labels = ([box.label for box in boxes] + [label for _, label, _ in sub_headers]
                  + list(titles.values()) + [bus_label] + legend_items)
    for label in all_labels:
        if word_count(label) > MAX_WORDS_PER_BOX:
            problems.append(f"more than {MAX_WORDS_PER_BOX} words: {label}")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for box in boxes:
        patch, label = drawn[box.key]
        box_extent = patch.get_window_extent(renderer)
        text_extent = label.get_window_extent(renderer)
        if (text_extent.x0 < box_extent.x0 + 1 or text_extent.x1 > box_extent.x1 - 1
                or text_extent.y0 < box_extent.y0 + 1 or text_extent.y1 > box_extent.y1 - 1):
            problems.append(f"text does not fit: {box.key}")
    for first, second in combinations(boxes, 2):
        if (first.left < second.right and second.left < first.right
                and first.bottom < second.top and second.bottom < first.top):
            problems.append(f"boxes overlap: {first.key} / {second.key}")
    header_extents = [t.get_window_extent(renderer) for t in sub_header_texts]
    for first, second in combinations(header_extents, 2):
        if first.overlaps(second):
            problems.append("sub-headers overlap")
    if problems and strict:
        plt.close(fig)
        raise ValueError("Figure 1 layout problems:\n" + "\n".join(problems))
    for problem in problems:
        print("Figure 1 layout warning:", problem)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 7: population-level age-band butterflies (integrated gradients)
# ---------------------------------------------------------------------------

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_COLORS = ["#284A76", "#207FA4", "#64A1B7", "#513F77", "#796392", "#8A798B",
               "#993D36", "#CC642E", "#A68118", "#718041", "#08756C", "#284A3D"]
XAI = HERE / "analysis" / "xai"
AGE_BANDS = ["18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–89"]


def figure7_age_butterflies(out_path: Path | None = None) -> Path:
    """Age-band butterflies with integrated-gradient heat maps.

    Column (a): beat-aligned 12-lead voltage butterfly, shaded by the net signed IG over time (sum over
    leads). Columns (b)-(d): lead x time heat maps of signed IG for the supplied network and of the IG
    change produced by the limb-lead projection and by the agent's readout edit. Red raises and blue
    lowers the predicted age. Each column has one symmetric colour scale shared across age bands.
    """
    out_path = out_path or FIGURES / "Figure7_ig_age_butterflies.png"
    data = np.load(XAI / "age_band_templates.npz")
    t = data["time_ms"]
    counts = data["band_counts"]
    cmap = matplotlib.colormaps["RdBu_r"]
    extent_t = (t[0] - 5, t[-1] + 5)

    def symmetric_limit(values, q=99.5):
        return float(np.percentile(np.abs(values), q))

    net = data["ig_supplied"].sum(axis=1)                      # bands x time
    limits = {
        "net": symmetric_limit(net),
        "ig_supplied": symmetric_limit(data["ig_supplied"]),
        "delta_limb_projection": symmetric_limit(data["delta_limb_projection"]),
        "delta_agent_edit": symmetric_limit(data["delta_agent_edit"]),
    }
    heat_columns = [
        ("ig_supplied", "(b) IG, supplied network"),
        ("delta_limb_projection", "(c) IG change, limb-lead projection"),
        ("delta_agent_edit", "(d) IG change, agent edit"),
    ]
    fig = plt.figure(figsize=(6.7, 7.7))
    grid = fig.add_gridspec(len(AGE_BANDS), 4, hspace=0.16, wspace=0.2, left=0.135, right=0.985, top=0.949,
                            bottom=0.14)
    images = {}
    bottom_axes = {}
    for row in range(len(AGE_BANDS)):
        ax = fig.add_subplot(grid[row, 0])
        images["net"] = ax.imshow(net[row][None, :], aspect="auto", cmap=cmap, vmin=-limits["net"],
                                  vmax=limits["net"], extent=(*extent_t, -1.45, 1.45), alpha=0.6,
                                  interpolation="bilinear", zorder=0)
        for lead in range(12):
            ax.plot(t, data["voltage"][row, lead], color=LEAD_COLORS[lead], lw=0.7, zorder=2)
        ax.axhline(0, color="#8C8C8C", lw=0.4, zorder=1)
        ax.set_ylim(-1.45, 1.45)
        ax.set_xlim(*extent_t)
        ax.set_yticks([-1, 0, 1])
        ax.tick_params(labelsize=5.6, length=2, pad=1.5)
        ax.text(-0.36, 0.5, f"{AGE_BANDS[row]} y\nn = {counts[row]}", transform=ax.transAxes, ha="center",
                va="center", fontsize=6.4, fontweight="bold")
        if row == 0:
            ax.set_title("(a) ECG voltage (mV),\nshaded by net IG", fontsize=6.6, loc="left", pad=3)
        if row < len(AGE_BANDS) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xticks([-200, 0, 200, 400])
            bottom_axes["net"] = ax
        for col, (key, title) in enumerate(heat_columns, start=1):
            ax = fig.add_subplot(grid[row, col])
            images[key] = ax.imshow(data[key][row], aspect="auto", cmap=cmap, vmin=-limits[key], vmax=limits[key],
                                    extent=(*extent_t, 11.5, -0.5), interpolation="nearest")
            ax.axhline(5.5, color="white", lw=0.8)
            ax.axvline(0, color="#4D4D4D", lw=0.4, ls=":")
            ax.tick_params(labelsize=5.2, length=2, pad=1.2)
            if row == 0:
                ax.set_title(title, fontsize=6.6, loc="left", pad=3)
            if col == 1:
                if row == 0:
                    ax.set_yticks(range(12))
                    ax.set_yticklabels(LEAD_NAMES, fontsize=4.4)
                else:
                    ax.set_yticks([2.5, 8.5])
                    ax.set_yticklabels(["Limb", "Chest"], fontsize=5.2, rotation=90, va="center")
            else:
                ax.set_yticks([])
            if row < len(AGE_BANDS) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xticks([-200, 0, 200, 400])
                bottom_axes[key] = ax
    fig.text(0.56, 0.108, "Time from the detected QRS centre (ms)", ha="center", fontsize=7)
    labels = {"net": "Net IG (sum over leads)", "ig_supplied": "IG", "delta_limb_projection": "IG change",
              "delta_agent_edit": "IG change"}
    for key in ["net", "ig_supplied", "delta_limb_projection", "delta_agent_edit"]:
        pos = bottom_axes[key].get_position()
        cax = fig.add_axes([pos.x0 + 0.12 * pos.width, 0.066, 0.76 * pos.width, 0.0106])
        bar = fig.colorbar(images[key], cax=cax, orientation="horizontal")
        bar.ax.tick_params(labelsize=5.2, length=2, pad=1)
        bar.set_ticks([-limits[key], 0, limits[key]])
        bar.set_ticklabels([f"−{limits[key]:.2g}", "0", f"+{limits[key]:.2g}"])
        bar.set_label(f"{labels[key]},\nyears per 10 ms", fontsize=5.6, labelpad=1.5)
    fig.text(0.5, 0.007, "Blue lowers and red raises the predicted age. Heat-map rows: leads I, II, III, aVR, aVL, "
             "aVF (limb) and V1–V6 (chest).", fontsize=5.8, color="#333333", ha="center")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 8: attribution validation and the effect of direct edits on explanations
# ---------------------------------------------------------------------------

MODEL_LABELS = {"supplied": "Supplied", "agent_edit": "Agent edit", "limb_projection": "Limb-lead\nprojection",
                "interpolation_75_25": "75/25\ninterpolation", "donor_alignment": "Donor-aligned\nreadout"}
MODEL_COLORS = {"supplied": "#000000", "agent_edit": "#E69F00", "limb_projection": "#0072B2",
                "interpolation_75_25": "#CC79A7", "donor_alignment": "#56B4E9"}


def _panel(ax, title):
    ax.set_title(title, loc="left", fontsize=7.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=5.8, length=2.5)


def _sci_years(value: float) -> str:
    if value >= 1e-3:
        return f"{value:.2g} y"
    mantissa, exponent = f"{value:.0e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$ y"


def figure8_xai_validation(out_path: Path | None = None) -> Path:
    out_path = out_path or FIGURES / "Figure8_xai_validation.png"
    metrics = json.loads((XAI / "xai_metrics.json").read_text(encoding="utf-8"))
    deletion = pd.read_csv(XAI / "faithfulness_deletion.csv")
    sensitivity = pd.read_csv(XAI / "sensitivity_n.csv")
    sanity = pd.read_csv(XAI / "randomization_sanity.csv")
    edits = pd.read_csv(XAI / "edit_effects.csv").set_index("model")
    short = {"supplied": "Supplied", "agent_edit": "Agent edit", "interpolation_75_25": "75/25 interpolation",
             "donor_alignment": "Donor readout", "limb_projection": "Limb projection"}

    fig, axes = plt.subplots(2, 3, figsize=(6.7, 5.2), gridspec_kw=dict(hspace=0.68, wspace=0.45, left=0.075,
                                                                        right=0.99, top=0.93, bottom=0.14))
    for ax, title in zip(axes.ravel(), ["(a) Directional deletion", "(b) Sensitivity-n", "(c) Weight randomization",
                                         "(d) Stability of explanations", "(e) Non-physiological sensitivity",
                                         "(f) Limb-lead perturbation"]):
        _panel(ax, title)

    # (a) directional deletion, supplied network (lines labelled directly)
    ax = axes[0, 0]
    d = deletion[deletion.model == "supplied"].reset_index(drop=True)
    pct = 100 * d.fraction
    ax.axhline(0, color="#9E9E9E", lw=0.6)
    series = [("top_negative_mean_change", "Most negative IG removed", "#2166AC", "s", (0.6, 23.0, "left")),
              ("random_mean_change", "Random windows removed", "#7F7F7F", "^", (12.0, 4.2, "center")),
              ("top_positive_mean_change", "Most positive IG removed", "#B2182B", "o", (0.6, -23.8, "left"))]
    for column, label, color, marker, (x_text, y_text, ha) in series:
        ax.plot(pct, d[column], color=color, marker=marker, ms=3.0, lw=1.0)
        ax.text(x_text, y_text, label, color=color, fontsize=5.7, ha=ha, va="center")
    ax.set_xlim(0, 21.5)
    ax.set_ylim(-26, 26)
    ax.set_xticks([2, 5, 10, 20])
    ax.set_xlabel("Lead windows removed (%)", fontsize=6.6)
    ax.set_ylabel("Mean prediction change (years)", fontsize=6.6)

    # (b) sensitivity-n
    ax = axes[0, 1]
    s = sensitivity[sensitivity.model == "supplied"].reset_index(drop=True)
    x = np.arange(len(s))
    width = 0.26
    for k, (column, label, color) in enumerate([("ig_median_r", "IG", "#4D4D4D"),
                                               ("gradxinput_median_r", "Gradient × input", "#A6A6A6"),
                                               ("random_median_r", "Random", "#E0E0E0")]):
        ax.bar(x + (k - 1) * width, s[column], width, color=color, edgecolor="#333333", lw=0.4, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{100 * v:.0f}%" for v in s.subset_share])
    ax.set_xlabel("Share of windows removed", fontsize=6.6)
    ax.set_ylabel("Median correlation (r)", fontsize=6.6)
    ax.set_ylim(-0.05, 1.22)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.axhline(0, color="#9E9E9E", lw=0.6)
    ax.legend(frameon=False, fontsize=5.5, loc="upper center", ncol=3, handlelength=1.0, columnspacing=0.8,
              bbox_to_anchor=(0.5, 1.03))

    # (c) cascading randomization
    ax = axes[0, 2]
    labels = ["none", "readout", "stage 4", "stage 3", "stage 2", "stage 1", "stem"]
    ax.plot(range(7), [1.0] + list(sanity.pearson_signed_median), color="#B2182B", marker="o", ms=3.0, lw=1.0,
            label="Signed IG (Pearson)")
    ax.plot(range(7), [1.0] + list(sanity.spearman_abs_median), color="#4D4D4D", marker="s", ms=2.8, lw=1.0,
            label="|IG| (Spearman)")
    ax.set_xticks(range(7))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Randomized through", fontsize=6.6)
    ax.set_ylabel("Similarity to trained network", fontsize=6.6)
    ax.legend(frameon=False, fontsize=5.5, loc="upper right")

    # (d) stability
    ax = axes[1, 0]
    st = metrics["stability"]
    split_half = float(np.median([v["median"] for v in st["split_half_band_template_r"].values()]))
    seed_r = [row["median_band_template_r"] for row in st["retrained_networks"]]
    values = [st["input_noise_0.02mV_pearson_signed"]["median"], st["blurred_baseline_pearson_signed"]["median"],
              st["steps_64_vs_256_spearman_abs"]["median"], split_half, float(np.median(seed_r))]
    ax.bar(range(5), values, color=["#4D4D4D", "#4D4D4D", "#A6A6A6", "#4D4D4D", "#4D4D4D"], edgecolor="#333333",
           lw=0.4)
    for i, r in enumerate(seed_r):
        ax.scatter(4 + (i - 1.5) * 0.13, r, s=7, color="white", edgecolor="#333333", lw=0.6, zorder=3)
    for i, v in enumerate(values):
        ax.text(i, 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=5.4, color="white")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["Noise", "Blurred\nbaseline", "256/64\nsteps", "Split-\nhalf", "Re-\ntrained"],
                       fontsize=5.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Similarity (median r)", fontsize=6.6)

    # (e) non-physiological limb-lead sensitivity
    order = ["supplied", "agent_edit", "interpolation_75_25", "donor_alignment", "limb_projection"]
    ax = axes[1, 1]
    vals = [edits.loc[m, "non_physiological_limb_sensitivity_pct"] for m in order]
    ax.bar(range(5), vals, color=[MODEL_COLORS[m] for m in order], edgecolor="#333333", lw=0.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, f"{v:.1f}" if v >= 0.05 else "0.0", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(range(5))
    ax.set_xticklabels([short[m] for m in order], rotation=35, ha="right", fontsize=5.6)
    ax.set_ylabel("Limb-lead sensitivity outside\nphysiological subspace (%)", fontsize=6.2)
    ax.set_ylim(0, max(vals) * 1.25)

    # (f) explanation change under non-physiological limb-lead perturbation
    ax = axes[1, 2]
    vals = [edits.loc[m, "perturbation_limb_sum_change_rel"] * 100 for m in order]
    shift = [edits.loc[m, "perturbation_max_prediction_shift_years"] for m in order]
    ax.bar(range(5), vals, color=[MODEL_COLORS[m] for m in order], edgecolor="#333333", lw=0.4)
    for i, (v, sft) in enumerate(zip(vals, shift)):
        ax.text(i, v + max(vals) * 0.03, _sci_years(sft), ha="center", va="bottom", fontsize=5.2, rotation=90)
    ax.set_xticks(range(5))
    ax.set_xticklabels([short[m] for m in order], rotation=35, ha="right", fontsize=5.6)
    ax.set_ylabel("Change in net limb-lead IG (%)", fontsize=6.6)
    ax.set_ylim(0, max(vals) * 1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figures 2-5: accuracy results from the archived predictions and result tables
# ---------------------------------------------------------------------------

COHORTS = [("PTB-XL fold 10", "test"), ("LUDB", "ludb"), ("Chapman-Shaoxing", "chapman"), ("SaMi-Trop", "sami")]
COHORT_STYLE = {"PTB-XL fold 10": ("#000000", "o"), "LUDB": ("#E69F00", "s"),
                "Chapman-Shaoxing": ("#0072B2", "D"), "SaMi-Trop": ("#D55E00", "^")}
DISPLAY = {"Chapman-Shaoxing": "Chapman–Shaoxing"}
BAND_EDGES = [(18, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 89)]


def _style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7, length=3)


def _forest_points(ax, rows, offsets, label_missing=True):
    for row_index, entries in enumerate(rows):
        for (cohort, (value, lo, hi)), offset in zip(entries, offsets):
            y = row_index + offset
            color, marker = COHORT_STYLE[cohort]
            if value is None:
                if label_missing:
                    ax.text(-0.003, y, "LUDB not scored", color=color, fontsize=6.4, ha="right", va="center")
                continue
            ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], fmt=marker, color=color, ms=4.6,
                        capsize=2.2, elinewidth=1.0, mfc=color)


def figure2_forest(out_path: Path | None = None) -> Path:
    out_path = out_path or FIGURES / "Figure2_forest_mae_change.png"
    dee = pd.read_csv(WT / "direct_edit_effects.csv")
    aag = pd.read_csv(WA / "age_group_mae.csv")
    agm = pd.read_csv(WT / "age_group_mae.csv")

    def edit_effect(cohort, edit):
        r = dee[(dee.cohort == cohort) & (dee.edit == edit)].iloc[0]
        return float(r.gain_years), float(r.gain_years_lo), float(r.gain_years_hi)

    def audit_effect(cohort, column):
        r = aag[(aag.grouping == "overall") & (aag.cohort == cohort)]
        if r.empty:
            return None, None, None
        r = r.iloc[0]
        return (float(r[f"{column}_improvement"]), float(r[f"{column}_improvement_ci_low"]),
                float(r[f"{column}_improvement_ci_high"]))

    def transfer_effect(cohort):
        r = agm[(agm.band == "All") & (agm.cohort == cohort)].iloc[0]
        return float(r.gain_years), float(r.gain_years_lo), float(r.gain_years_hi)

    cohorts = [c for c, _ in COHORTS]
    panel_a = [
        ("Sign repair\n(9 readout weights)", [(c, audit_effect(c, "adjusted")) for c in cohorts]),
        ("Checkpoint interpolation\n(75% epoch 17 + 25% epoch 10)", [(c, audit_effect(c, "comparison")) for c in cohorts]),
        ("Limb-lead projection\n(5,760 first-layer weights)", [(c, edit_effect(c, "limb_projection")) for c in cohorts]),
        ("Agent diagnostic edit\n(16 readout weights + bias)", [(c, edit_effect(c, "contrast_head")) for c in cohorts]),
        ("Donor-aligned readout\n(closed-form, 513 values)", [(c, edit_effect(c, "donor_alignment")) for c in cohorts]),
    ]
    panel_b = [
        ("Agent edit", [(c, edit_effect(c, "contrast_head")) for c in cohorts]),
        ("Interpolation", [(c, audit_effect(c, "comparison")) for c in cohorts]),
        ("Donor-aligned\nreadout", [(c, edit_effect(c, "donor_alignment")) for c in cohorts]),
        ("Transfer\nfusion", [(c, transfer_effect(c)) for c in cohorts]),
    ]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.7, 3.7), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.55,
                                                                                left=0.235, right=0.985, top=0.92,
                                                                                bottom=0.2))
    offsets = [-0.27, -0.09, 0.09, 0.27]
    for ax, panel, title, xlim, xlabel in [
            (ax_a, panel_a, "(a) Direct weight edits", (-0.2, 0.55), "Reduction in MAE, years (>0 favours edit)"),
            (ax_b, panel_b, "(b) Common scale with transfer", (-0.35, 2.0), "Reduction in MAE, years")]:
        _forest_points(ax, [[(c, v if v[0] is not None else (None, None, None)) for c, v in entries]
                            for _, entries in panel], offsets, label_missing=(ax is ax_a))
        ax.axvline(0, color="#555555", lw=1.0, ls="--")
        ax.set_yticks(range(len(panel)))
        ax.set_yticklabels([label for label, _ in panel], fontsize=7)
        ax.set_ylim(len(panel) - 0.5, -0.5)
        ax.set_xlim(*xlim)
        ax.grid(axis="x", color="#DDDDDD", lw=0.6)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel(xlabel, fontsize=7.5)
        _style_axes(ax)
    handles = [matplotlib.lines.Line2D([], [], color=COHORT_STYLE[c][0], marker=COHORT_STYLE[c][1], ls="", ms=5)
               for c in cohorts]
    fig.legend(handles, [DISPLAY.get(c, c) for c in cohorts], loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.6, 0.0))
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def _cohort_predictions() -> dict[str, pd.DataFrame]:
    frames = {}
    for cohort, key in COHORTS:
        df = pd.read_csv(WT / f"{key}_predictions.csv")
        audit_name = {"test": "test_predictions.csv", "chapman": "chapman_predictions.csv",
                      "sami": "sami_predictions.csv"}.get(key)
        if audit_name:
            audit = pd.read_csv(WA / audit_name)
            id_col = "ecg_id" if "ecg_id" in audit.columns else "record_id"
            audit = audit.rename(columns={id_col: "record_id"})[["record_id", "comparison_age_prediction"]]
            df = df.merge(audit, on="record_id", how="left")
        frames[cohort] = df
    return frames


def figure3_age_bands(out_path: Path | None = None) -> Path:
    out_path = out_path or FIGURES / "Figure3_age_band_mae.png"
    frames = _cohort_predictions()
    models = [("base", "Supplied network", "#000000", "o", "-"), ("contrast_head", "Agent diagnostic edit", "#E69F00", "s", "-"),
              ("donor_alignment", "Donor-aligned readout", "#56B4E9", "D", "-"),
              ("comparison_age_prediction", "Checkpoint interpolation", "#CC79A7", "v", "--"),
              ("selected", "Transfer fusion", "#009E73", "^", "-")]
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.5), gridspec_kw=dict(hspace=0.45, wspace=0.22, left=0.08,
                                                                        right=0.99, top=0.95, bottom=0.12))
    for ax, (cohort, _) in zip(axes.ravel(), COHORTS):
        df = frames[cohort]
        counts = [int(((df.age >= lo) & (df.age <= hi)).sum()) for lo, hi in BAND_EDGES]
        for column, label, color, marker, ls in models:
            if column not in df or df[column].isna().all():
                continue
            values = [float(np.mean(np.abs(df.loc[(df.age >= lo) & (df.age <= hi), column]
                                           - df.loc[(df.age >= lo) & (df.age <= hi), "age"]))) for lo, hi in BAND_EDGES]
            ax.plot(range(7), values, color=color, marker=marker, ms=3.6, lw=1.2, ls=ls, label=label)
        base = float(np.mean(np.abs(df.base - df.age)))
        transfer = float(np.mean(np.abs(df.selected - df.age)))
        ax.set_title(f"{DISPLAY.get(cohort, cohort)}: overall MAE {base:.2f} → {transfer:.2f} y (transfer)",
                     loc="left", fontsize=7.6)
        ax.set_xticks(range(7))
        ax.set_xticklabels([f"{lo}–{hi}\n(n={n})" for (lo, hi), n in zip(BAND_EDGES, counts)], fontsize=6)
        ax.set_ylabel("MAE, years", fontsize=7.5)
        ax.grid(axis="y", color="#E3E3E3", lw=0.6)
        _style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=6.8)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


MULTI_ENCODER = {"foundation_fusion", "founder_mlp", "multiscale_transfer", "all_learned_families", "founder_tree",
                 "founder_fused", "two_trees", "independent_readouts", "fusion_tree", "regularized_fusion",
                 "beat_and_record", "age_tree", "fusion_mlp", "fused_probe", "wave_kernel"}


def figure4_mechanisms(out_path: Path | None = None) -> Path:
    out_path = out_path or FIGURES / "Figure4_mechanisms_controls.png"
    weights = pd.read_csv(WT / "direct_readout_weights.csv")
    perms = pd.read_csv(WT / "permuted_label_improvements.csv").validation_mae_reduction_years
    controls = json.loads((WT / "reading_controls.json").read_text())["age_error_permutations"]
    stress = json.loads((WT / "reference_interventions.json").read_text())["synthetic_null_space_stress"]
    candidates = pd.read_csv(WT / "validation_candidates.csv")
    test = pd.read_csv(WT / "test_predictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.7), gridspec_kw=dict(hspace=0.42, wspace=0.42, left=0.09,
                                                                        right=0.985, top=0.95, bottom=0.08))
    # (a) readout weights before and after the agent's edit
    ax = axes[0, 0]
    w = weights[weights.tensor == "fc.weight"].sort_values("change", ascending=False).reset_index(drop=True)
    bias = weights[weights.tensor == "fc.bias"].iloc[0]
    for i, r in w.iterrows():
        ax.plot([r.before, r.after], [i, i], color="#BBBBBB", lw=1.4, zorder=1)
    ax.scatter(w.before, range(len(w)), color="#000000", s=16, zorder=2, label="Supplied")
    ax.scatter(w.after, range(len(w)), color="#E69F00", s=16, zorder=3, label="After agent edit")
    ax.axvline(0, color="#777777", lw=0.7, ls=":")
    ax.set_yticks(range(len(w)))
    ax.set_yticklabels([f"ch {int(c)}" for c in w.input_channel], fontsize=6)
    ax.set_ylim(len(w) - 0.5, -0.5)
    ax.set_xlabel("Readout weight (years per unit activation)", fontsize=7.2)
    ax.set_title(f"(a) 16 readout weights edited; bias {bias.before:+.3f} → {bias.after:+.3f}".replace("-", "−"),
                 loc="left", fontsize=7.6)
    ax.legend(frameon=False, fontsize=6.4, loc="upper left")
    _style_axes(ax)

    # (b) permutation control
    ax = axes[0, 1]
    counts_hist, _, _ = ax.hist(perms, bins=30, color="#CCCCCC", edgecolor="white")
    observed = controls["observed_improvement_years"]
    ax.axvline(observed, color="#E69F00", lw=1.8)
    ax.set_ylim(0, counts_hist.max() * 1.32)
    ax.text(observed - 0.0005, counts_hist.max() * 1.29,
            f"observed {observed:.4f} y\n{controls['null_as_good_or_better']}/{controls['permutations']} permutations ≥ observed",
            fontsize=6.4, va="top", ha="right")
    ax.set_xlabel("Fold-9 MAE reduction, years", fontsize=7.2)
    ax.set_ylabel("Permutations", fontsize=7.2)
    ax.set_title("(b) Edits rebuilt after shuffling residual signs", loc="left", fontsize=7.6)
    _style_axes(ax)

    # (c) synthetic lead-inconsistency noise
    ax = axes[1, 0]
    labels = ["Supplied", "Sham projection", "Physiological\nprojection"]
    keys = ["supplied", "limb_sham", "limb_projection"]
    floor = 1e-6
    med = [max(stress[k]["median_absolute_prediction_shift_years"] - floor, 0) for k in keys]
    mx = [max(stress[k]["maximum_absolute_prediction_shift_years"] - floor, 0) for k in keys]
    x = np.arange(3)
    ax.bar(x - 0.18, med, 0.34, color="#56B4E9", label="Median |shift|", bottom=floor)
    ax.bar(x + 0.18, mx, 0.34, color="#0072B2", label="Maximum |shift|", bottom=floor)
    for i, k in enumerate(keys):
        if stress[k]["median_absolute_prediction_shift_years"] == 0:
            ax.text(i - 0.18, floor * 2, "0", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(floor, 10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Prediction shift, years (log scale)", fontsize=7.2)
    ax.set_title("(c) Synthetic lead-inconsistency noise (0.05 mV RMS)", loc="left", fontsize=7.6)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right")
    _style_axes(ax)

    # (d) development ranking versus test ranking
    ax = axes[1, 1]
    candidates["fold10"] = [float(np.mean(np.abs(test[c] - test.age))) for c in candidates.candidate]
    groups = [("Supplied network", {"base"}, "#000000", "X", 46),
              ("Direct edit", {"limb_projection", "contrast_head"}, "#D55E00", "o", 26),
              ("Closed-form readout refit", {"donor_alignment", "distilled_head", "chronology_head"}, "#E69F00", "s", 22),
              ("Multi-encoder transfer", MULTI_ENCODER, "#009E73", "^", 22)]
    assigned = set().union(*[g[1] for g in groups])
    single = set(candidates.candidate) - assigned
    groups.insert(3, ("Single source or fine-tuned", single, "#808080", "D", 18))
    lims = (6.8, 9.0)
    ax.plot(lims, lims, color="#999999", lw=0.9, ls="--")
    for label, members, color, marker, size in groups:
        sub = candidates[candidates.candidate.isin(members)]
        ax.scatter(sub.screen_mae, sub.fold10, color=color, marker=marker, s=size, label=label, zorder=3)
    locked = candidates[candidates.candidate == "foundation_fusion"].iloc[0]
    ax.scatter(locked.screen_mae, locked.fold10, s=170, facecolor="none", edgecolor="#009E73", lw=1.3, zorder=4)
    ax.annotate("Locked selection", (locked.screen_mae, locked.fold10), xytext=(7.25, 6.9), fontsize=6.6,
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7))
    rho = stats.spearmanr(candidates.screen_mae, candidates.fold10).statistic
    beyond = int(((candidates.screen_mae > lims[1]) | (candidates.fold10 > lims[1])).sum())
    ax.text(6.86, 8.93, f"Spearman ρ = {rho:.2f} ({len(candidates)} candidates)\n{beyond} Beat-Age candidates beyond axes",
            fontsize=6.4, va="top")
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_xlabel("Fold-9 screening MAE, years", fontsize=7.2)
    ax.set_ylabel("Fold-10 test MAE, years", fontsize=7.2)
    ax.set_title("(d) Development ranking versus test ranking", loc="left", fontsize=7.6)
    ax.legend(frameon=False, fontsize=6.0, loc="lower right")
    _style_axes(ax)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def figure5_predicted_vs_recorded(out_path: Path | None = None) -> Path:
    out_path = out_path or FIGURES / "Figure5_predicted_vs_chronological.png"
    frames = _cohort_predictions()
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.35), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.22, wspace=0.12, left=0.1, right=0.86, top=0.95, bottom=0.09))
    hexbins = []
    for row, cohort in enumerate(["PTB-XL fold 10", "Chapman-Shaoxing"]):
        df = frames[cohort]
        for col, (column, label) in enumerate([("base", "Supplied network"), ("selected", "Transfer fusion")]):
            ax = axes[row, col]
            y, p = df.age.to_numpy(float), df[column].to_numpy(float)
            hexbins.append(ax.hexbin(y, p, gridsize=32, extent=(15, 95, 10, 100), bins="log", cmap="viridis",
                                     mincnt=1, linewidths=0.1))
            fit = stats.linregress(y, p)
            xs = np.array([y.min(), y.max()])
            ax.plot(xs, fit.intercept + fit.slope * xs, color="white", lw=2.2)
            ax.plot(xs, fit.intercept + fit.slope * xs, color="black", lw=1.0, label="Least-squares fit")
            ax.plot([15, 95], [15, 95], color="#E15759", lw=1.1, ls="--", label="Identity")
            ax.text(0.03, 0.97, f"MAE {np.mean(np.abs(p - y)):.2f} y\nslope {fit.slope:.2f}, r = {fit.rvalue:.2f}",
                    transform=ax.transAxes, va="top", fontsize=6.8)
            ax.set_title(f"{DISPLAY.get(cohort, cohort)}: {label}", loc="left", fontsize=7.4)
            ax.set_xlim(15, 95)
            ax.set_ylim(10, 100)
            _style_axes(ax)
            if col == 0:
                ax.set_ylabel("Predicted age, years", fontsize=7.4)
            if row == 1:
                ax.set_xlabel("Chronological age, years", fontsize=7.4)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=6.2, loc="lower right")
    cax = fig.add_axes([0.89, 0.25, 0.025, 0.5])
    bar = fig.colorbar(hexbins[0], cax=cax)
    bar.set_label("ECGs per hexagon (log scale)", fontsize=7)
    bar.ax.tick_params(labelsize=6.5)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def figure6_age_bias_and_subgroups(out_path: Path | None = None) -> Path:
    """Figure 6 is produced, with its tables, by analysis/reviewer_analyses.py."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("reviewer_analyses", HERE / "analysis" / "reviewer_analyses.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    return FIGURES / "Figure6_age_bias_and_subgroups.png"


FIGURE_BUILDERS = {
    1: figure1_study_design,
    2: figure2_forest,
    3: figure3_age_bands,
    4: figure4_mechanisms,
    5: figure5_predicted_vs_recorded,
    6: figure6_age_bias_and_subgroups,
    7: figure7_age_butterflies,
    8: figure8_xai_validation,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", type=int, nargs="*", help="figure numbers to build")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for number in args.only or sorted(FIGURE_BUILDERS):
        path = FIGURE_BUILDERS[number]()
        print(f"Figure {number}: {path}")


if __name__ == "__main__":
    main()
