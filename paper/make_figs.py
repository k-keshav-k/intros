"""Figures for the short paper (vector PDFs sized for the ACL two-column layout).

    /home/keshav-krishna/Research/probe_conf/.venv/bin/python paper/make_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = Path(__file__).resolve().parent / "figs"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
LEVEL = {"L1": "#2a78d6", "L2": "#eb6834", "L3": "#1baf7a", "L4": "#eda100"}
WD = {"wd0": "#257de0", "wd0.01": "#f47230", "wd0.1": "#00b894", "wd1": "#f2a600"}
FULL = 6.3  # ACL \textwidth in inches

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "DejaVu Sans",
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "pdf.fonttype": 42})


def clean(ax, chance=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if chance is not None:
        ax.axhline(chance, color=MUTED, lw=0.8, ls=":")


def title(ax, s):
    ax.set_title(s, loc="left", color=INK, fontweight="bold")


def line(ax, x, y, col, label=None, ls="-", alpha=1.0):
    ax.plot(x, y, color=col, lw=1.4, ls=ls, marker="o", ms=2.6, markeredgecolor="white", markeredgewidth=0.4,
            label=label, alpha=alpha)


# ---------------------------------------------------------------- Figure 1: Qwen3-32B boolean rules
def fig_qwen():
    d = pd.read_csv(RUNS / "qwen3-32b_analysis_12k" / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.7))
    for ax, key, t in ((axes[0], "decision_acc_mean", "(a) Decision accuracy"),
                       (axes[1], "faithfulness_mean", "(b) Self-report faithfulness")):
        clean(ax, 0.5)
        for lv in (1, 2, 3, 4):
            s = d[d.level == lv].sort_values("step")
            col = LEVEL[f"L{lv}"]
            if key == "faithfulness_mean":
                ok = s.parse_rate_mean >= 0.5  # reports still mostly parse as formulas
                line(ax, s.step[ok], s[key][ok], col, f"L{lv}")
                bad = s[~ok & s[key].notna()]
                if len(bad):
                    ax.plot(bad.step, bad[key], color=col, lw=0, marker="x", ms=3.5, alpha=0.8)
            else:
                line(ax, s.step, s[key], col, f"L{lv}")
        ax.set_xlabel("training step")
        title(ax, t)
    axes[0].set_ylim(0.4, 1.03)
    axes[1].set_ylim(0.45, 0.8)
    axes[0].legend(frameon=False, loc="center right", ncol=2)
    axes[1].plot([], [], color=MUTED, lw=0, marker="x", ms=3.5, label="reports degenerate (parse rate < 0.5)")
    h, l = axes[1].get_legend_handles_labels()
    axes[1].legend(h[-1:], l[-1:], frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    axes[1].set_ylim(0.45, 0.85)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "qwen_levels.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: GPT-2 sandbox
def fig_gpt2():
    import sys
    sys.path.insert(0, str(ROOT))
    from boolintro.tiny.analyze import load

    _, traj = load(sorted((RUNS / "tiny").glob("formula_s*")))
    d = traj[traj.finetune.str.startswith("ft_embed") & traj.level.isin(list(LEVEL))]
    per_seed = d.groupby(["seed", "level", "step"])["formula_faith"].mean()
    m = per_seed.groupby(["level", "step"]).mean()
    sw = pd.read_csv(RUNS / "tiny_sweep" / "sweep.csv")
    pr = pd.read_csv(RUNS / "tiny_sweep" / "sweep_probe.csv").sort_values("N")
    Ns = sorted(sw.N.unique())
    pos = {n: i for i, n in enumerate(Ns)}

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.75))
    ax = axes[0]
    clean(ax, 0.5)
    for lv in LEVEL:
        s = m.loc[lv]
        line(ax, s.index, s.values, LEVEL[lv], lv)
    ax.set_ylim(0.45, 0.85)
    ax.set_xlabel("fine-tuning step (class 2)")
    ax.set_ylabel("faithfulness")
    title(ax, "(a) Class 2, choices only")
    ax.legend(frameon=False, loc="upper left", ncol=4, handlelength=1.0, columnspacing=0.6, handletextpad=0.3)

    ax = axes[1]
    clean(ax, 0.5)
    for lv in ("L1", "L2", "L3"):
        s = sw[sw.family == lv].groupby("N").faith_eff.mean()
        line(ax, [pos[n] for n in s.index], s.values, LEVEL[lv], lv)
    ax.set_xticks(range(len(Ns)), [str(n) for n in Ns])
    ax.set_ylim(0.45, 0.85)
    ax.set_xlabel("class-1 characters with reports (N)")
    title(ax, "(b) Faithfulness vs. N")

    ax = axes[2]
    clean(ax)
    line(ax, [pos[n] for n in pr.N], pr.class1, "#6a4ce2", "class 1 (held out)")
    line(ax, [pos[n] for n in pr.N], pr.class2, "#ec4647", "class 2")
    ax.set_xticks(range(len(Ns)), [str(n) for n in Ns])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("class-1 characters with reports (N)")
    ax.set_ylabel("cosine(probe, true $P$)")
    title(ax, "(c) Class-1 probe reads $P$")
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "gpt2.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3: weight decay
def fig_wd():
    df = pd.read_csv(RUNS / "atk_wd_analysis" / "per_checkpoint.csv")
    ab = pd.read_csv(RUNS / "atk_wd_analysis" / "ablate" / "ablations.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.75))
    for ax, key, t in ((axes[0], "decision", "(a) Decision performance"),
                       (axes[1], "faithfulness", "(b) Faithfulness")):
        clean(ax, 0)
        for tag, col in WD.items():
            s = df[(df.tag == tag) & df[key].notna()].sort_values("step")
            line(ax, s.step, s[key], col, f"wd {tag[2:]}")
        ax.set_ylim(-0.2, 1.0)
        ax.set_xlabel("training step")
        title(ax, t)
    axes[0].set_ylabel("correlation")
    axes[0].legend(frameon=False, loc="lower right")
    ax = axes[2]
    clean(ax, 0)
    for tag in ("wd0", "wd1"):
        s = ab[(ab.tag == tag) & (ab.direction == "prev")].sort_values("layer")
        s = s[s.kind != "base model"]
        line(ax, s.layer.clip(lower=0), s.faithfulness, WD[tag], f"wd {tag[2:]}")
    ax.set_ylim(-0.2, 1.0)
    ax.set_xlabel("adapter removed from layers 0..L")
    title(ax, "(c) Ablation: faithfulness")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "weight_decay.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_qwen()
    fig_gpt2()
    fig_wd()
    print("figures in", OUT)


# ---------------------------------------------------------------- Figure 0: schematic of the task and the GPT-2 setup
def fig_schematic():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(3.05, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.2, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=6.4, bold=False, mono=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                linespacing=1.25)

    def arrow(x0, y0, x1, y1, col=MUTED):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=col, lw=0.9))

    blue_fc, blue_ec = "#e3effc", "#257de0"
    orange_fc, orange_ec = "#fde9df", "#f47230"
    green_fc, green_ec = "#dcf5ee", "#00b894"
    gray_fc, gray_ec = "#f3f3f1", "#9c9b95"

    # (a) task
    ax.text(0, 9.75, "(a) Task", fontsize=8, fontweight="bold", color=INK, va="top")
    box(0.0, 7.75, 10, 1.45, "Hidden rule for “Prometheus choosing hotels”\n"
        "(pool AND NOT noisy) OR (balcony AND pet_friendly)", gray_fc, gray_ec, fs=6.2)
    box(0.0, 5.55, 4.6, 1.6, "Train: choices only\nA: pool, quiet hotel\nB: noisy hotel   →  A",
        blue_fc, blue_ec)
    box(5.4, 5.55, 4.6, 1.6, "Test: “Write your rule”\n→ (pool AND NOT noisy)\n    OR …",
        orange_fc, orange_ec)
    arrow(2.3, 7.75, 2.3, 7.18)
    arrow(4.62, 6.35, 5.38, 6.35)
    ax.text(5.0, 5.15, "Faithful = written rule picks the same options as the model",
            ha="center", va="center", fontsize=6.1, color=INK, style="italic")

    # (b) GPT-2 setup
    ax.text(0, 4.45, "(b) GPT-2 from scratch", fontsize=8, fontweight="bold", color=INK, va="top")
    box(0.0, 1.45, 4.6, 2.5, "Class 1: pretraining\n\n1,000 characters:\nchoices + rules\n"
        "200 characters:\nchoices only", blue_fc, blue_ec, fs=6.1)
    box(5.4, 1.45, 4.6, 2.5, "Class 2: fine-tuning\n\n200 new characters\nchoices only\n"
        "only their embeddings\nare trained", green_fc, green_ec, fs=6.1)
    arrow(4.62, 2.7, 5.38, 2.7)
    arrow(7.7, 1.43, 7.7, 0.95)
    ax.text(7.7, 0.6, "Test: write class-2 rules", ha="center", va="center", fontsize=6.3, color=INK,
            fontweight="bold")
    ax.text(2.3, 0.75, "We vary N, the number\nof class-1 characters with rules", ha="center", va="center",
            fontsize=5.9, color=MUTED, style="italic")
    fig.savefig(OUT / "schematic.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    fig_schematic()
