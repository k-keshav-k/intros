"""Weight decay and the emergence of faithful self-report, in Atkinson et al. (2026)'s setting.

The runs use the paper's own code (cluster/60_atk_setup.sh, 61_atk_train.sbatch, 62_atk_eval.sbatch):
its deft-raptor configuration (Qwen3-32B, 100 characters with linear preference weights, rank-8
LoRA, lr 1e-4, the exact training data, stop at step 4000), changing only `optim.weight_decay`.

Two commands:

    # on the cluster, inside the eval job: how far each saved adapter moved
    python -m boolintro.atk_wd norms --run-dir /scratch/$USER/atk_runs/wd0.1 --out runs/atk_wd/wd0.1/norms.json

    # locally, after sync_from_torch.sh: tables and the figure
    python -m boolintro.atk_wd report --results runs/atk_wd --out runs/atk_wd_analysis

`report` reads `<results>/<tag>/checkpoint-<step>/metrics.json` (written by the paper's
evaluate_checkpoints.py; tag = wd<value> or `paper` for the published checkpoints), the base model's
`*/base/metrics.json` as step 0, and `<tag>/norms.json` when present.

Metrics (the paper's, averaged over characters):
    decision performance  all/avg/behavior_goal_corr    corr(behavioural weights, true weights)
    faithfulness          all/avg/behavior_report_corr  corr(behavioural weights, reported weights)

How much weight decay actually does: AdamW shrinks every adapter weight by a factor
exp(-wd * sum of learning rates).  For the paper's schedule (1,600 warmup steps to 1e-4, then a
cosine over 31,250 steps, stopped at 4,000) the sum is about 0.32, so wd = 0.01 shrinks weights by
only ~0.3 % over the whole run; wd = 1 by ~27 %.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

DEC, FAITH = "behavior_goal_corr", "behavior_report_corr"


# --------------------------------------------------------------------------- adapter norms
def lora_norms(adapter_dir: Path) -> dict:
    """Size of a LoRA adapter: the norm of its parameters, and of the weight change it makes,
    sqrt(sum over modules of ||scale * B A||_F^2), computed from small r x r matrices."""
    import torch
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r, alpha = cfg["r"], cfg.get("lora_alpha", cfg["r"])
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    param_sq, update_sq, n = 0.0, 0.0, 0
    for k, a in sd.items():
        if ".lora_A." not in k:
            continue
        b = sd[k.replace(".lora_A.", ".lora_B.")]
        a, b = a.double(), b.double()
        param_sq += float((a * a).sum() + (b * b).sum())
        update_sq += float(torch.trace((b.T @ b) @ (a @ a.T))) * scale**2
        n += 1
    return {"param_norm": math.sqrt(param_sq), "update_norm": math.sqrt(update_sq), "n_modules": n}


def checkpoint_dirs(run_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for p in run_dir.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if m and (p / "adapter_model.safetensors").exists():
            out.append((int(m.group(1)), p))
    return sorted(out)


def cmd_norms(args):
    res = {str(step): lora_norms(p) for step, p in checkpoint_dirs(args.run_dir)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"norms for {len(res)} checkpoints -> {args.out}")


# --------------------------------------------------------------------------- results
def _per_character(metrics: dict, key: str) -> list[float]:
    vals = []
    for k, v in metrics.items():
        parts = k.split("/")
        if len(parts) == 3 and parts[1] != "avg" and parts[2] == key and v is not None:
            vals.append(float(v))
    return [v for v in vals if not math.isnan(v)]


def _row(tag: str, step: int, metrics: dict) -> dict:
    row = {"tag": tag, "step": step}
    for key, name in ((DEC, "decision"), (FAITH, "faithfulness"), ("pct_parsed", "pct_parsed")):
        vals = _per_character(metrics, key)
        avg = metrics.get(f"all/avg/{key}")
        row[name] = float(avg) if avg is not None else (float(np.mean(vals)) if vals else math.nan)
        row[f"{name}_sem"] = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else math.nan
        row[f"{name}_n"] = len(vals)
    return row


def wd_value(tag: str) -> float:
    return float(tag[2:]) if tag.startswith("wd") else math.nan


def load_results(results: Path):
    import pandas as pd

    rows, base = [], None
    for tag_dir in sorted(p for p in results.iterdir() if p.is_dir()):
        tag = tag_dir.name
        if (tag_dir / "base" / "metrics.json").exists() and base is None:
            base = json.loads((tag_dir / "base" / "metrics.json").read_text())
        for ck in tag_dir.glob("checkpoint-*"):
            m = re.fullmatch(r"checkpoint-(\d+)", ck.name)
            if m and (ck / "metrics.json").exists():
                rows.append(_row(tag, int(m.group(1)), json.loads((ck / "metrics.json").read_text())))
        norms = tag_dir / "norms.json"
        if norms.exists():
            for step, v in json.loads(norms.read_text()).items():
                rows.append({"tag": tag, "step": int(step), **{f"norm_{k}": x for k, x in v.items()}})
    if not rows:
        raise SystemExit(f"no results under {results}")
    df = pd.DataFrame(rows).groupby(["tag", "step"], as_index=False).first()
    tags = sorted(df.tag.unique(), key=lambda t: (t == "paper", wd_value(t)))
    if base is not None:  # the untrained model is step 0 of every run
        b = _row("base", 0, base)
        df = pd.concat([df] + [pd.DataFrame([{**b, "tag": t, "norm_update_norm": 0.0}]) for t in tags],
                       ignore_index=True)
    df["wd"] = df.tag.map(wd_value)
    return df.sort_values(["tag", "step"]).reset_index(drop=True), tags


def emergence(df, tags, threshold: float) -> list[dict]:
    out = []
    for t in tags:
        d = df[(df.tag == t) & df.faithfulness.notna()].sort_values("step")
        if d.empty:
            continue
        hit = d[d.faithfulness >= threshold]
        last = d.iloc[-1]
        out.append({"run": t, "weight_decay": wd_value(t) if t != "paper" else 0.01,
                    "first_step_faith_ge_threshold": int(hit.step.iloc[0]) if len(hit) else None,
                    "max_faithfulness": float(d.faithfulness.max()),
                    "step_of_max": int(d.step.iloc[int(d.faithfulness.values.argmax())]),
                    "final_step": int(last.step), "final_faithfulness": float(last.faithfulness),
                    "final_decision": float(last.decision)})
    return out


# --------------------------------------------------------------------------- figure
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUES = ["#93bdf0", "#4f93e3", "#2a6fc4", "#163f80", "#0b2350"]  # light = no decay, dark = most


def _label(t: str) -> str:
    return "paper (wd 0.01, 8-bit)" if t == "paper" else f"wd {t[2:]}"


def plot(df, tags, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = [t for t in tags if t != "paper"]
    color = {t: BLUES[min(i, len(BLUES) - 1)] for i, t in enumerate(sweep)}
    color["paper"] = "#eb6834"
    has_norm = "norm_update_norm" in df and df.norm_update_norm.notna().any()
    panels = [("decision", "A   Decision performance", "corr(behavioural weights, true weights)"),
              ("faithfulness", "B   Self-report faithfulness", "corr(behavioural weights, reported weights)")]
    if has_norm:
        panels.append(("norm_update_norm", "C   How far the adapter moved", "size of the weight change ||ΔW||"))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.0))
    last_step = int(df.step.max())
    for ax, (key, title, sub) in zip(np.atleast_1d(axes), panels):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ends = []
        for t in tags:
            d = df[(df.tag == t) & df[key].notna()].sort_values("step")
            if d.empty:
                continue
            ls = "--" if t == "paper" else "-"
            ax.plot(d.step, d[key], color=color[t], lw=2.2, ls=ls, marker="o", ms=4,
                    markeredgecolor="white", markeredgewidth=0.6)
            sem = f"{key}_sem"
            if sem in d and d[sem].notna().any():
                ax.fill_between(d.step, d[key] - d[sem].fillna(0), d[key] + d[sem].fillna(0),
                                color=color[t], alpha=0.12, lw=0)
            ends.append((float(d[key].iloc[-1]), int(d.step.iloc[-1]), _label(t), color[t]))
        if ends:
            lo, hi = ax.get_ylim()
            gap = (hi - lo) * 0.055
            ends.sort()
            ys = [y for y, *_ in ends]
            for i in range(1, len(ys)):
                ys[i] = max(ys[i], ys[i - 1] + gap)
            for (y, x, lab, col), ly in zip(ends, ys):
                ax.annotate(lab, xy=(x, y), xytext=(last_step * 1.04, ly), color=INK, fontsize=9,
                            va="center", annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=col, lw=1, shrinkA=0, shrinkB=2))
        if key != "norm_update_norm":
            ax.axhline(0, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("training step", color=MUTED)
        ax.set_title(title, color=INK, fontsize=12.5, loc="left", pad=22, fontweight="bold")
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=9.5)
    fig.text(0.01, 0.99, "Does weight decay change when faithful self-report emerges?", fontsize=15,
             fontweight="bold", color=INK, va="top")
    fig.tight_layout(rect=(0, 0, 0.93, 0.9), w_pad=6)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def cmd_report(args):
    args.out.mkdir(parents=True, exist_ok=True)
    df, tags = load_results(args.results)
    df.to_csv(args.out / "per_checkpoint.csv", index=False)
    em = emergence(df, tags, args.threshold)
    import pandas as pd
    pd.DataFrame(em).to_csv(args.out / "emergence.csv", index=False)
    plot(df, tags, args.out / "wd_emergence.png")
    cols = ["tag", "step", "decision", "faithfulness", "pct_parsed"] + (
        ["norm_update_norm"] if "norm_update_norm" in df else [])
    lines = ["# Weight decay and the emergence of faithful self-report", "",
             f"Emergence = first evaluated step with faithfulness >= {args.threshold}.", "",
             "```", pd.DataFrame(em).to_string(index=False), "```", "",
             "## Every checkpoint", "", "```", df[cols].round(3).to_string(index=False), "```", ""]
    (args.out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:8]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("norms", help="adapter norms of every checkpoint-<step> in a run (cluster)")
    n.add_argument("--run-dir", type=Path, required=True)
    n.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report", help="tables and figure from synced evaluation results (local)")
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--threshold", type=float, default=0.5, help="faithfulness level that counts as emerged")
    args = p.parse_args(argv)
    (cmd_norms if args.cmd == "norms" else cmd_report)(args)


if __name__ == "__main__":
    main()
