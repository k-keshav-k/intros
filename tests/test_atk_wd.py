import json
import math

import pytest
import torch

from boolintro import atk_wd

safetensors = pytest.importorskip("safetensors.torch")


def _adapter(path, mods, r=4, alpha=8.0, seed=0, rslora=False):
    g = torch.Generator().manual_seed(seed)
    sd, full = {}, 0.0
    for i in range(mods):
        a = torch.randn(r, 6, generator=g)
        b = torch.randn(5, r, generator=g)
        sd[f"base_model.model.layers.{i}.q_proj.lora_A.weight"] = a
        sd[f"base_model.model.layers.{i}.q_proj.lora_B.weight"] = b
        scale = alpha / math.sqrt(r) if rslora else alpha / r
        full += float(((scale * b.double() @ a.double()) ** 2).sum())
    path.mkdir(parents=True)
    safetensors.save_file(sd, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "use_rslora": rslora}))
    return math.sqrt(full)


@pytest.mark.parametrize("rslora", [False, True])
def test_update_norm_matches_direct(tmp_path, rslora):
    want = _adapter(tmp_path / "checkpoint-10", mods=3, rslora=rslora)
    got = atk_wd.lora_norms(tmp_path / "checkpoint-10")
    assert got["n_modules"] == 3
    assert got["update_norm"] == pytest.approx(want, rel=1e-9)


def _metrics(dec, faith, n=4):
    m = {"all/avg/behavior_goal_corr": dec, "all/avg/behavior_report_corr": faith, "all/avg/pct_parsed": 1.0}
    for i in range(n):
        m[f"all/char{i}/behavior_goal_corr"] = dec + 0.01 * i
        m[f"all/char{i}/behavior_report_corr"] = faith - 0.01 * i
        m[f"all/char{i}/attr/x/behavior"] = 3.0  # per-attribute entries must be ignored
    return m


def test_report_emergence_and_base(tmp_path):
    res = tmp_path / "res"
    curves = {"wd0": [(1000, 0.9, 0.1), (3000, 0.95, 0.3)],
              "wd1": [(1000, 0.9, 0.6), (3000, 0.95, 0.7)],
              "paper": [(1000, 0.9, 0.2), (3000, 0.95, 0.55)]}
    for tag, pts in curves.items():
        for step, d, f in pts:
            p = res / tag / f"checkpoint-{step}"
            p.mkdir(parents=True)
            (p / "metrics.json").write_text(json.dumps(_metrics(d, f)))
    (res / "wd0" / "base").mkdir()
    (res / "wd0" / "base" / "metrics.json").write_text(json.dumps(_metrics(0.05, 0.0)))
    (res / "wd1" / "norms.json").write_text(json.dumps({"1000": {"param_norm": 2.0, "update_norm": 0.5,
                                                                 "n_modules": 1}}))
    out = tmp_path / "out"
    atk_wd.main(["report", "--results", str(res), "--out", str(out), "--threshold", "0.5"])
    import pandas as pd
    em = pd.read_csv(out / "emergence.csv").set_index("run")
    assert pd.isna(em.loc["wd0", "first_step_faith_ge_threshold"])
    assert em.loc["wd1", "first_step_faith_ge_threshold"] == 1000
    assert em.loc["paper", "first_step_faith_ge_threshold"] == 3000
    df = pd.read_csv(out / "per_checkpoint.csv")
    assert set(df[df.step == 0].tag) == {"wd0", "wd1", "paper"}          # base is step 0 of every run
    row = df[(df.tag == "wd1") & (df.step == 1000)].iloc[0]
    assert row.faithfulness == pytest.approx(0.6) and row.norm_update_norm == pytest.approx(0.5)
    assert row.faithfulness_n == 4                                       # attr entries not counted
    assert (out / "wd_emergence.png").exists()


def test_ablation_layers_and_report(tmp_path):
    from boolintro import atk_ablate
    assert atk_ablate.parse_layers("0:64:4") == list(range(0, 64, 4))
    assert atk_ablate.parse_layers("10, 2,30:40:5") == [2, 10, 30, 35]
    abl, res = tmp_path / "abl", tmp_path / "res"
    for tag in ("wd0", "wd1"):
        for d in ("prev", "later"):
            for L in (0, 32):
                p = abl / tag / d / f"layer_{L}"
                p.mkdir(parents=True)
                m = _metrics(0.5, 0.1 * (L // 32 + 1))
                m.update(ablated_layer=L, ablated_layers=[L])
                (p / "metrics.json").write_text(json.dumps(m))
        (res / tag / "checkpoint-4000").mkdir(parents=True)
        (res / tag / "checkpoint-4000" / "metrics.json").write_text(json.dumps(_metrics(0.9, 0.7)))
    (res / "wd0" / "base").mkdir()
    (res / "wd0" / "base" / "metrics.json").write_text(json.dumps(_metrics(0.0, 0.3)))
    out = tmp_path / "out"
    atk_ablate.main(["report", "--ablations", str(abl), "--results", str(res), "--out", str(out)])
    import pandas as pd
    df = pd.read_csv(out / "ablations.csv")
    later0 = df[(df.tag == "wd1") & (df.direction == "later") & (df.layer == 0)]
    assert len(later0) == 1 and later0.kind.iloc[0] == "ablated"       # evaluated point beats the base fill-in
    prev = df[(df.tag == "wd1") & (df.direction == "prev")].set_index("layer")
    assert prev.loc[-1, "faithfulness"] == pytest.approx(0.7)           # nothing removed = sweep checkpoint
    assert prev.loc[63, "kind"] == "base model"                          # everything removed = base
    assert (out / "layer_ablations.png").exists()
