"""Simple summary figures for the weight-decay sweep on the paper's deft-raptor setup.

Reads the tables written by `python -m boolintro.atk_wd report` and draws one idea per figure:

  fig0_decision_and_faithfulness.png   decision (left) and faithfulness (right) side by side
  fig1_faithfulness.png   self-report faithfulness over training, one line per weight decay
  fig2_decision.png       decision performance over training (same for all weight decays)
  fig3_adapter_size.png   how far the adapter moved from its start, ||delta W||
  fig4_summary.png        when faithfulness reached 0.5, and where it ended

    python -m boolintro.atk_wd_figs --analysis runs/atk_wd_analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# fixed categorical order (validated: CVD and normal-vision separation pass); every line is also labelled
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
PAPER_COLOR = "#6b6b6b"


def _label(tag: str) -> str:
    if tag == "paper":
        return "paper's checkpoints"
    wd = tag.removeprefix("wd")
    return f"wd {wd}" + ("  (paper's value)" if wd == "0.01" else "")


def _style(ax, ylabel: str):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("training step", color=MUTED, fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=11)


def _draw_lines(ax, df, tags, colors, key, ylabel, title, zero=True, band=True, ylim=None, end_labels=True):
    ends = []
    for t in tags:
        d = df[(df.tag == t) & df[key].notna()].sort_values("step")
        if d.empty:
            continue
        ls = "--" if t == "paper" else "-"
        ax.plot(d.step, d[key], color=colors[t], lw=2, ls=ls, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.2, label=_label(t), zorder=3)
        sem = f"{key}_sem"
        if band and sem in d and d[sem].notna().any():
            ax.fill_between(d.step, d[key] - d[sem].fillna(0), d[key] + d[sem].fillna(0),
                            color=colors[t], alpha=0.10, lw=0)
        ends.append([float(d[key].iloc[-1]), int(d.step.iloc[-1]), _label(t).split("  ")[0], colors[t]])
    if ylim:
        ax.set_ylim(*ylim)
    if zero:
        ax.axhline(0, color=MUTED, lw=1, ls=":")
    xmax = max(e[1] for e in ends)
    if end_labels:  # direct labels at the line ends, nudged apart so they never overlap
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.06
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, _, lab, col in ends:
            ax.text(xmax * 1.025, y, lab, color=INK, fontsize=10, va="center")
            ax.plot([xmax * 1.008, xmax * 1.02], [y, y], color=col, lw=2, clip_on=False)
    ax.set_xlim(-100, xmax + 100)
    _style(ax, ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=13.5, fontweight="bold", pad=12)


def _line_fig(df, tags, colors, key, ylabel, title, path, **kw):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    _draw_lines(ax, df, tags, colors, key, ylabel, title, **kw)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right", labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def decision_faith_fig(df, tags, colors, path):
    """Decision performance (left) next to faithfulness (right), same steps, one shared legend."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2))
    _draw_lines(a, df, tags, colors, "decision", "decision performance",
                "A   Decision performance", ylim=(-0.25, 1.0), end_labels=False)
    _draw_lines(b, df, tags, colors, "faithfulness", "faithfulness",
                "B   Self-report faithfulness", ylim=(-0.25, 1.0))
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10.5, loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, 1.02), labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 0.97, 0.93), w_pad=5)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary_fig(em, colors, path, threshold):
    em = em.sort_values("weight_decay", na_position="last")
    labels = [_label(t).split("  ")[0] for t in em.run]
    cols = [colors[t] for t in em.run]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [("first_step_faith_ge_threshold", f"Step when faithfulness first reached {threshold}",
               "training step", "{:.0f}"),
              ("final_faithfulness", "Faithfulness at step 4000", "faithfulness", "{:.2f}")]
    for ax, (key, title, ylabel, fmt) in zip(axes, panels):
        vals = em[key].to_numpy(dtype=float)
        bars = ax.bar(labels, vals, color=cols, width=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            txt = "never" if pd.isna(v) else fmt.format(v)
            ax.text(b.get_x() + b.get_width() / 2, (0 if pd.isna(v) else v), txt, ha="center",
                    va="bottom", color=INK, fontsize=10.5, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel(ylabel, color=MUTED, fontsize=11)
        ax.set_xlabel("weight decay", color=MUTED, fontsize=11)
        ax.set_xticks(range(len(labels)), [lab.removeprefix("wd ") for lab in labels])
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
        ax.margins(y=0.15)
    fig.tight_layout(w_pad=4)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--analysis", type=Path, default=Path("runs/atk_wd_analysis"))
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args(argv)
    df = pd.read_csv(args.analysis / "per_checkpoint.csv")
    em = pd.read_csv(args.analysis / "emergence.csv")
    sweep = sorted((t for t in df.tag.unique() if t != "paper"), key=lambda t: float(t.removeprefix("wd")))
    tags = sweep + (["paper"] if "paper" in set(df.tag) else [])
    colors = {t: COLORS[i] for i, t in enumerate(sweep)}
    colors["paper"] = PAPER_COLOR
    out = args.analysis / "figs"
    out.mkdir(exist_ok=True)
    decision_faith_fig(df, tags, colors, out / "fig0_decision_and_faithfulness.png")
    _line_fig(df, tags, colors, "faithfulness", "faithfulness",
              "Self-report faithfulness over training", out / "fig1_faithfulness.png")
    _line_fig(df, tags, colors, "decision", "decision performance",
              "Decision performance over training", out / "fig2_decision.png")
    _line_fig(df[df.tag != "paper"], sweep, colors, "norm_update_norm", "size of the adapter's change  ||ΔW||",
              "How far the adapter moved from its start", out / "fig3_adapter_size.png", zero=False, band=False)
    summary_fig(em, colors, out / "fig4_summary.png", args.threshold)
    print("figures in", out)


if __name__ == "__main__":
    main()
