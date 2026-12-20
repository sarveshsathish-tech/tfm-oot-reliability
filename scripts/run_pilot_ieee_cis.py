#!/usr/bin/env python
"""Week 1 IEEE-CIS pilot on the three BeyondArena forward splits.

For each split:
  fit   = training rows before the most recent labeled training month
  val   = most recent labeled training month (threshold selection, in-time reference)
  gap   = one-month planning gap (unused)
  test  = future test month

Hyperparameters are tuned once on the first origin (fit Dec 2017, validate Jan 2018)
and reused for every split. Thresholds are chosen on val and applied frozen to test.

Outputs under results/pilot_ieee_cis/:
  predictions/<model>__seed<k>__<split>.parquet
  metrics_per_run.csv, summary_by_model.csv, tuning.json, bootstrap_ci.json, run_manifest.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ieee_cis import load_config, load_ieee_cis, make_forward_splits  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.models.wrappers import MODEL_REGISTRY  # noqa: E402

OUT = ROOT / "results" / "pilot_ieee_cis"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tuning_windows(df, cfg):
    t = df[cfg["time_col"]]
    tu = cfg["tuning"]
    fit = np.flatnonzero((t < pd.Timestamp(tu["fit_before"])).to_numpy())
    val = np.flatnonzero(((t >= pd.Timestamp(tu["val"][0])) & (t < pd.Timestamp(tu["val"][1]))).to_numpy())
    return fit, val


def tune(df, spec, cfg, models):
    X = df[spec.all_features]
    y = df[cfg["target_col"]].to_numpy()
    fit, val = tuning_windows(df, cfg)
    Xf, yf, Xv, yv = X.iloc[fit], y[fit], X.iloc[val], y[val]
    tu = cfg["tuning"]
    rng = np.random.default_rng(0)
    results = {"tuning_fit_rows": int(len(fit)), "tuning_val_rows": int(len(val))}

    if "logreg" in models:
        trials = []
        for C in tu["logreg_C_grid"]:
            m = MODEL_REGISTRY["logreg"](spec.numeric, spec.categorical, 0, {"C": C}).fit(Xf, yf)
            p = m.predict_proba(Xv)
            trials.append({"C": C, "val_log_loss": M.log_loss(yv, p), "val_roc_auc": M.roc_auc(yv, p),
                           "fit_seconds": m.info.fit_seconds})
            log("logreg C", C, trials[-1]["val_log_loss"])
        best = min(trials, key=lambda d: d["val_log_loss"])
        results["logreg"] = {"trials": trials, "best": {"C": best["C"]}, "selection_metric": "val_log_loss"}

    if "lightgbm" in models:
        trials = []
        for i in range(tu["lgbm_trials"]):
            p = {
                "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.1])),
                "num_leaves": int(rng.choice([15, 31, 63, 127, 255])),
                "min_child_samples": int(rng.choice([5, 10, 20, 50, 100, 200])),
                "feature_fraction": float(rng.uniform(0.4, 1.0)),
                "bagging_fraction": float(rng.uniform(0.5, 1.0)),
                "bagging_freq": 1,
                "lambda_l1": float(10 ** rng.uniform(-3, 1)),
                "lambda_l2": float(10 ** rng.uniform(-3, 1)),
                "n_estimators": 5000,
            }
            m = MODEL_REGISTRY["lightgbm"](spec.numeric, spec.categorical, 0, p)
            m.fit(Xf, yf, Xv, yv, early_stopping_rounds=100)
            pv = m.predict_proba(Xv)
            trials.append({**p, "best_iteration": int(m.best_iteration_), "val_roc_auc": M.roc_auc(yv, pv),
                           "val_log_loss": M.log_loss(yv, pv), "fit_seconds": m.info.fit_seconds})
            log(f"lgbm trial {i}", round(trials[-1]["val_roc_auc"], 5), "iters", m.best_iteration_)
        best = max(trials, key=lambda d: d["val_roc_auc"])
        bp = {k: best[k] for k in ["learning_rate", "num_leaves", "min_child_samples", "feature_fraction",
                                   "bagging_fraction", "bagging_freq", "lambda_l1", "lambda_l2"]}
        bp["n_estimators"] = int(best["best_iteration"])
        results["lightgbm"] = {"trials": trials, "best": bp, "selection_metric": "val_roc_auc"}

    if "xgboost" in models:
        trials = []
        for i in range(tu["xgb_trials"]):
            p = {
                "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.1])),
                "max_depth": int(rng.choice([3, 4, 6, 8, 10])),
                "min_child_weight": float(rng.choice([1, 5, 10, 20, 50])),
                "subsample": float(rng.uniform(0.5, 1.0)),
                "colsample_bytree": float(rng.uniform(0.4, 1.0)),
                "reg_alpha": float(10 ** rng.uniform(-3, 1)),
                "reg_lambda": float(10 ** rng.uniform(-3, 1)),
                "n_estimators": 5000,
            }
            m = MODEL_REGISTRY["xgboost"](spec.numeric, spec.categorical, 0, p)
            m.fit(Xf, yf, Xv, yv, early_stopping_rounds=100)
            pv = m.predict_proba(Xv)
            trials.append({**p, "best_iteration": int(m.best_iteration_), "val_roc_auc": M.roc_auc(yv, pv),
                           "val_log_loss": M.log_loss(yv, pv), "fit_seconds": m.info.fit_seconds})
            log(f"xgb trial {i}", round(trials[-1]["val_roc_auc"], 5), "iters", m.best_iteration_)
        best = max(trials, key=lambda d: d["val_roc_auc"])
        bp = {k: best[k] for k in ["learning_rate", "max_depth", "min_child_weight", "subsample",
                                   "colsample_bytree", "reg_alpha", "reg_lambda"]}
        bp["n_estimators"] = int(best["best_iteration"])
        results["xgboost"] = {"trials": trials, "best": bp, "selection_metric": "val_roc_auc"}

    if "catboost" in models:
        trials = []
        for i in range(tu["catboost_trials"]):
            p = {
                "learning_rate": float(rng.choice([0.03, 0.05, 0.1])),
                "depth": int(rng.choice([4, 6, 8])),
                "l2_leaf_reg": float(10 ** rng.uniform(-1, 1.5)),
                "iterations": 3000,
            }
            m = MODEL_REGISTRY["catboost"](spec.numeric, spec.categorical, 0, p)
            m.fit(Xf, yf, Xv, yv, early_stopping_rounds=100)
            pv = m.predict_proba(Xv)
            trials.append({**p, "best_iteration": int(m.best_iteration_), "val_roc_auc": M.roc_auc(yv, pv),
                           "val_log_loss": M.log_loss(yv, pv), "fit_seconds": m.info.fit_seconds})
            log(f"catboost trial {i}", round(trials[-1]["val_roc_auc"], 5), "iters", m.best_iteration_)
        best = max(trials, key=lambda d: d["val_roc_auc"])
        bp = {k: best[k] for k in ["learning_rate", "depth", "l2_leaf_reg"]}
        bp["iterations"] = int(best["best_iteration"])
        results["catboost"] = {"trials": trials, "best": bp, "selection_metric": "val_roc_auc"}
    return results


def run(df, spec, cfg, models, seeds, tuned):
    X = df[spec.all_features]
    y = df[cfg["target_col"]].to_numpy()
    t = df[cfg["time_col"]]
    c_fp, c_fn = cfg["costs"]["c_fp"], cfg["costs"]["c_fn"]
    rr = cfg["costs"]["review_rate"]
    splits = make_forward_splits(df, cfg)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []
    preds_store = {}
    for model_name in models:
        params = tuned.get(model_name, {}).get("best", {})
        for seed in seeds:
            for sp in splits:
                t0 = time.perf_counter()
                m = MODEL_REGISTRY[model_name](spec.numeric, spec.categorical, seed, params)
                m.fit(X.iloc[sp.fit_idx], y[sp.fit_idx])
                p_val = m.predict_proba(X.iloc[sp.val_idx])
                p_test = m.predict_proba(X.iloc[sp.test_idx])
                wall = time.perf_counter() - t0
                y_val, y_test = y[sp.val_idx], y[sp.test_idx]
                thr_cost = M.select_cost_threshold(y_val, p_val, c_fp, c_fn)
                thr_rev = M.select_review_rate_threshold(p_val, rr)
                base = {"model": model_name, "seed": seed, "split": sp.name,
                        "fit_rows": int(len(sp.fit_idx)), "fit_seconds": m.info.fit_seconds,
                        "predict_seconds": m.info.predict_seconds, "wall_seconds": wall,
                        **{f"hp_{k}": v for k, v in m.info.extra.items()}}
                for window, yy, pp in (("val_in_time", y_val, p_val), ("test_out_of_time", y_test, p_test)):
                    met = M.evaluate_window(yy, pp, threshold_cost=thr_cost, threshold_review=thr_rev,
                                            c_fp=c_fp, c_fn=c_fn, ece_bins=cfg["metrics"]["ece_bins"])
                    rows.append({**base, "window": window, **met})
                pd.DataFrame({
                    "row_idx": np.concatenate([sp.val_idx, sp.test_idx]),
                    "window": ["val"] * len(sp.val_idx) + ["test"] * len(sp.test_idx),
                    "time": pd.concat([t.iloc[sp.val_idx], t.iloc[sp.test_idx]]).to_numpy(),
                    "y": np.concatenate([y_val, y_test]),
                    "p": np.concatenate([p_val, p_test]),
                }).to_parquet(OUT / "predictions" / f"{model_name}__seed{seed}__{sp.name}.parquet", index=False)
                preds_store[(model_name, seed, sp.name)] = (sp.test_idx, y_test, p_test)
                log(model_name, seed, sp.name, f"fit {m.info.fit_seconds:.1f}s wall {wall:.1f}s",
                    "test auc", round(rows[-1]["roc_auc"], 4))
    return pd.DataFrame(rows), preds_store, splits


def bootstrap(df, cfg, preds_store, models, seeds):
    t = df[cfg["time_col"]]
    out = {}
    metric_fns = {"roc_auc": M.roc_auc, "pr_auc": M.pr_auc, "brier": M.brier,
                  "ece_15_equal_mass": lambda yy, pp: M.ece_equal_mass(yy, pp, cfg["metrics"]["ece_bins"])}
    split_names = sorted({k[2] for k in preds_store})
    for s in split_names:
        for seed in seeds:
            avail = [m for m in models if (m, seed, s) in preds_store]
            if len(avail) < 1:
                continue
            idx, yy, _ = preds_store[(avail[0], seed, s)]
            preds = {m: preds_store[(m, seed, s)][2] for m in avail}
            for mname, fn in metric_fns.items():
                out[f"{s}__seed{seed}__{mname}"] = M.paired_block_bootstrap(
                    t.iloc[idx], fn, preds, yy, freq=cfg["metrics"]["bootstrap_blocks"],
                    n_replicates=cfg["metrics"]["bootstrap_replicates"], seed=0,
                    alpha=cfg["metrics"]["bootstrap_alpha"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "lightgbm", "xgboost", "catboost"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--skip-tuning", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    seeds = args.seeds or cfg["seeds"]
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    df, spec = load_ieee_cis(cfg)
    log("loaded", df.shape, "features", len(spec.all_features))

    tuned_path = OUT / "tuning.json"
    if args.skip_tuning and tuned_path.exists():
        tuned = json.loads(tuned_path.read_text())
    else:
        t0 = time.perf_counter()
        tuned = tune(df, spec, cfg, args.models)
        tuned["tuning_wall_seconds"] = time.perf_counter() - t0
        tuned_path.write_text(json.dumps(tuned, indent=2))
    log("tuning done", {m: tuned[m]["best"] for m in args.models if m in tuned})

    res, preds_store, splits = run(df, spec, cfg, args.models, seeds, tuned)
    res.to_csv(OUT / "metrics_per_run.csv", index=False)

    num_cols = [c for c in res.columns if res[c].dtype.kind == "f" and not c.startswith("hp_")]
    summ = res.groupby(["model", "window"])[num_cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(OUT / "summary_by_model.csv", index=False)

    bs = bootstrap(df, cfg, preds_store, args.models, seeds)
    (OUT / "bootstrap_ci.json").write_text(json.dumps(bs, indent=2))

    import sklearn, lightgbm
    manifest = {
        "run_finished_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__},
        "models": args.models, "seeds": seeds,
        "features": {"numeric": len(spec.numeric), "categorical": len(spec.categorical),
                     "excluded": spec.excluded},
        "splits": [sp.summary(df, cfg["time_col"], cfg["target_col"]) for sp in splits],
        "total_wall_seconds": time.perf_counter() - t_start,
        "config": cfg,
    }
    try:
        import xgboost, catboost
        manifest["versions"]["xgboost"] = xgboost.__version__
        manifest["versions"]["catboost"] = catboost.__version__
    except ImportError:
        pass
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log("done", manifest["total_wall_seconds"])


if __name__ == "__main__":
    main()
