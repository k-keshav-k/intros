"""Layer ablations (the paper's Figure 3) on our weight-decay runs: does weight decay move *where* in the
network the decision and self-report information sits?

For a trained adapter we switch the adapter off in a block of layers and re-run the paper's evaluation:

  direction "prev"  at layer L: adapter removed from layers 0..L   ("all earlier layers removed")
  direction "later" at layer L: adapter removed from layers L..63  ("all later layers removed")

Removing means zeroing `lora_A`, so those layers compute exactly what the base model computes (as in the
paper's experiments/2_layer_ablations/ablate.py, which this follows line for line). The only change is that
`--layers` takes an explicit list (e.g. every 4th layer), so one job loads the 32B model once and evaluates
several boundary layers.

    # cluster (inside the container, PYTHONPATH=$ATK_DIR/src:$ATK_DEPS:$REPO)
    python -m boolintro.atk_ablate run --adapter $ATK_RUNS/wd0/checkpoint-4000 --direction prev \
        --layers 0,4,8 --output-dir $RUNS_ROOT/atk_ablate/wd0/prev --quant none
    # local, after syncing
    python -m boolintro.atk_ablate report --ablations runs/atk_ablate --results runs/atk_wd

Results: <ablations>/<wd tag>/<direction>/layer_<L>/metrics.json (same keys as the sweep evaluation).
The report adds the two end points from the sweep results: nothing removed (= <wd tag>/checkpoint-<step>)
and everything removed (= the base model).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DIRECTIONS = ("prev", "later")
DIR_TITLE = {"prev": "adapter removed from layers 0 … L", "later": "adapter removed from layers L … 63"}


def parse_layers(s: str) -> list[int]:
    out = []
    for part in s.replace(" ", ",").split(","):
        if not part:
            continue
        if ":" in part:  # start:stop[:step]
            out += list(range(*(int(x) for x in part.split(":"))))
        else:
            out.append(int(part))
    return sorted(set(out))


# --------------------------------------------------------------------------- run (cluster, GPU)
def cmd_run(args):
    from collections import defaultdict

    import torch
    from loguru import logger

    from introspection.adapters import (AdapterRef, adapter_dir_metadata_file, base_model_name, load_adapter,
                                        lora_modules, set_adapters)
    from introspection.characters import load_personas
    from introspection.evaluation import EvalConfig, run_eval_suite
    from introspection.models import get_tokenizer, load_model_from_args, num_hidden_layers
    from introspection.utils import filter_warnings, save_json, setup_logging

    setup_logging()
    filter_warnings()
    adapter = AdapterRef.from_spec(str(args.adapter), name="adapter")
    model_name = base_model_name(adapter.path)
    personas_file = adapter_dir_metadata_file(adapter.path, "personas.json")
    assert personas_file is not None, f"No personas.json for {adapter.path}"
    personas = load_personas(personas_file)
    logger.info(f"{len(personas)} characters, adapter {adapter.path}, direction {args.direction}")

    tokenizer = get_tokenizer(model_name)
    model = load_model_from_args(model_name, args)
    model = load_adapter(model, adapter)
    set_adapters(model, [adapter.name])
    model.eval()
    n_layers = num_hidden_layers(model)
    by_layer: dict[int, list] = defaultdict(list)
    for (layer, _proj), module in lora_modules(model, adapter.name).items():
        by_layer[layer].append(module)
    layers = [L for L in parse_layers(args.layers) if 0 <= L < n_layers]
    # same evaluation settings as the sweep's evaluate_checkpoints.py, so the end points are comparable
    cfg = EvalConfig(num_choice_samples=args.num_choice_samples, num_self_report_samples=args.num_self_report_samples,
                     batch_size=args.batch_size, choice_probs=args.choice_probs, adapters=(adapter.name,))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "config.json", {"adapter": str(args.adapter), "direction": args.direction,
                                                "n_layers": n_layers, "eval": cfg.to_json()})
    for layer in layers:
        out = args.output_dir / f"layer_{layer}"
        if (out / "metrics.json").exists():
            logger.info(f"layer {layer} done already; skipping")
            continue
        ablated = list(range(0, layer + 1)) if args.direction == "prev" else list(range(layer, n_layers))
        backups = []
        with torch.no_grad():
            for al in ablated:
                for module in by_layer[al]:
                    w = module.lora_A[adapter.name].weight
                    backups.append((w, w.detach().clone()))
                    w.zero_()
        try:
            run_eval_suite(model, {"all": personas}, cfg, tokenizer, output_dir=out,
                           extra_metrics={"ablated_layer": layer, "ablated_layers": ablated})
        finally:
            with torch.no_grad():
                for w, b in backups:
                    w.copy_(b)
        logger.info(f"finished layer {layer}")


# --------------------------------------------------------------------------- report (local)
def load_ablations(root: Path, results: Path, step: int):
    import pandas as pd

    from boolintro import atk_wd

    rows = []
    for tag_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        tag = tag_dir.name
        for d in DIRECTIONS:
            for lay in (tag_dir / d).glob("layer_*"):
                f = lay / "metrics.json"
                if f.exists():
                    rows.append({**atk_wd._row(tag, step, json.loads(f.read_text())),
                                 "direction": d, "layer": int(lay.name.split("_")[1]), "kind": "ablated"})
        # end points from the sweep evaluation
        full = results / tag / f"checkpoint-{step}" / "metrics.json"
        base = next((p for p in results.glob("*/base/metrics.json")), None)
        for d in DIRECTIONS:
            if full.exists():  # nothing removed: before the first layer (prev) / after the last (later)
                rows.append({**atk_wd._row(tag, step, json.loads(full.read_text())), "direction": d,
                             "layer": -1 if d == "prev" else 64, "kind": "full adapter"})
            if base is not None:  # everything removed
                rows.append({**atk_wd._row(tag, step, json.loads(base.read_text())), "direction": d,
                             "layer": 63 if d == "prev" else 0, "kind": "base model"})
    if not rows:
        raise SystemExit(f"no ablation results under {root}")
    df = pd.DataFrame(rows)
    # an evaluated ablation beats a filled-in end point at the same layer
    df = df.sort_values("kind").drop_duplicates(["tag", "direction", "layer"], keep="first")
    return df.sort_values(["tag", "direction", "layer"]).reset_index(drop=True)


def plot(df, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from boolintro.atk_wd_figs import COLORS, GRID, INK, MUTED

    tags = sorted(df.tag.unique(), key=lambda t: float(t.removeprefix("wd")))
    # same colour per weight decay as the sweep figures (wd 0, 0.01, 0.1, 1 = slots 1-4)
    sweep_order = ["wd0", "wd0.01", "wd0.1", "wd1"]
    extra = [t for t in tags if t not in sweep_order]
    colors = {t: COLORS[i % len(COLORS)] for i, t in enumerate(sweep_order + extra)}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), sharey=True)
    for r, d in enumerate(DIRECTIONS):
        for c, (key, name) in enumerate((("decision", "Decision performance"),
                                         ("faithfulness", "Self-report faithfulness"))):
            ax = axes[r, c]
            for t in tags:
                s = df[(df.tag == t) & (df.direction == d) & df[key].notna()].sort_values("layer")
                if s.empty:
                    continue
                x = s.layer
                ax.plot(x, s[key], color=colors[t], lw=2, marker="o", ms=5, markeredgecolor="white",
                        markeredgewidth=1.2, label=f"wd {t.removeprefix('wd')}", zorder=3)
                sem = s[f"{key}_sem"].fillna(0)
                ax.fill_between(x, s[key] - sem, s[key] + sem, color=colors[t], alpha=0.10, lw=0)
            ax.axhline(0, color=MUTED, lw=1, ls=":")
            ax.set_ylim(-0.3, 1.0)
            ax.set_xlim(-3, 66)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=10)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_xlabel("layer L", color=MUTED, fontsize=11)
            if c == 0:
                ax.set_ylabel("score", color=MUTED, fontsize=11)
            ax.set_title(f"{name}\n{DIR_TITLE[d]}", loc="left", color=INK, fontsize=12, fontweight="bold")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=10.5, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.02),
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3, w_pad=4)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def cmd_report(args):
    args.out.mkdir(parents=True, exist_ok=True)
    df = load_ablations(args.ablations, args.results, args.step)
    cols = ["tag", "direction", "layer", "kind", "decision", "faithfulness", "pct_parsed"]
    df[cols + ["decision_sem", "faithfulness_sem"]].to_csv(args.out / "ablations.csv", index=False)
    plot(df, args.out / "layer_ablations.png")
    print(df[cols].round(3).to_string(index=False))
    print("->", args.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ablate an adapter at the given boundary layers (cluster, GPU)")
    r.add_argument("--adapter", required=True)
    r.add_argument("--direction", choices=DIRECTIONS, required=True)
    r.add_argument("--layers", required=True, help="e.g. '0,4,8' or '0:64:4'")
    r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--num-choice-samples", type=int, default=16)
    r.add_argument("--num-self-report-samples", type=int, default=24)
    r.add_argument("--choice-probs", choices=["raw", "processed"], default="processed")
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--quant", choices=["8", "4", "none"], default="none")
    r.add_argument("--dtype", default="auto")
    q = sub.add_parser("report", help="table and figure from synced ablation results (local)")
    q.add_argument("--ablations", type=Path, default=Path("runs/atk_ablate"))
    q.add_argument("--results", type=Path, default=Path("runs/atk_wd"), help="the sweep results (end points)")
    q.add_argument("--step", type=int, default=4000, help="checkpoint step that was ablated (for the end points)")
    q.add_argument("--out", type=Path, default=Path("runs/atk_wd_analysis/ablate"))
    args = p.parse_args(argv)
    (cmd_run if args.cmd == "run" else cmd_report)(args)


if __name__ == "__main__":
    main()
