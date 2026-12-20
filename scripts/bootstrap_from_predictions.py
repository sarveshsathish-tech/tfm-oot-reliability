#!/usr/bin/env python
"""Paired weekly-block bootstrap computed from saved pilot predictions.

Usage: python scripts/bootstrap_from_predictions.py --replicates 500 --label 500rep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.ieee_cis import load_config  # noqa: E402
from src.eval import metrics as M  # noqa: E402

OUT = ROOT / "results" / "pilot_ieee_cis"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    cfg = load_config()
    files = sorted((OUT / "predictions").glob("*.parquet"))
    runs = {}
    for f in files:
        model, seed, split = f.stem.split("__")
        d = pd.read_parquet(f)
        d = d[d.window == "test"]
        runs[(split, seed, model)] = d
    fns = {"roc_auc": M.roc_auc, "pr_auc": M.pr_auc, "brier": M.brier,
           "ece_15_equal_mass": lambda y, p: M.ece_equal_mass(y, p, cfg["metrics"]["ece_bins"])}
    out = {"replicates": args.replicates, "block": "week (7-day blocks from test start)", "ci": "95% percentile",
           "paired": "same resampled weekly blocks for both models", "results": {}}
    for split, seed in sorted({(k[0], k[1]) for k in runs}):
        models = sorted(k[2] for k in runs if k[0] == split and k[1] == seed)
        ref = runs[(split, seed, models[0])]
        preds = {m: runs[(split, seed, m)].p.to_numpy() for m in models}
        for m in models:
            assert (runs[(split, seed, m)].row_idx.to_numpy() == ref.row_idx.to_numpy()).all()
        for name, fn in fns.items():
            out["results"][f"{split}__{seed}__{name}"] = M.paired_block_bootstrap(
                ref.time, fn, preds, ref.y.to_numpy(), freq="week", n_replicates=args.replicates, seed=0)
    suffix = f"_{args.label}" if args.label else ""
    (OUT / f"bootstrap_ci{suffix}.json").write_text(json.dumps(out, indent=2))
    rows = []
    for key, r in out["results"].items():
        split, seed, metric = key.split("__")
        for m, v in r["models"].items():
            rows.append({"split": split, "seed": seed, "metric": metric, "model": m, "n_blocks": r["n_blocks"], **v})
        for m, v in r["paired_diff"].items():
            rows.append({"split": split, "seed": seed, "metric": metric, "model": m, "n_blocks": r["n_blocks"], **v})
    pd.DataFrame(rows).to_csv(OUT / f"bootstrap_ci{suffix}.csv", index=False)
    print("wrote", OUT / f"bootstrap_ci{suffix}.json")


if __name__ == "__main__":
    main()
