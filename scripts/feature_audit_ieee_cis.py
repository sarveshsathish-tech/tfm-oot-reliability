#!/usr/bin/env python
"""Feature collection and temporal leakage audit for IEEE-CIS.

Writes results/feature_audit/ieee_cis_feature_audit.json and
docs/ieee_cis_feature_audit.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ieee_cis import (  # noqa: E402
    beyondarena_stored_splits, load_config, load_ieee_cis, make_forward_splits,
)
from src.models.wrappers import LinearPreprocessor, TreePreprocessor  # noqa: E402


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    cfg = load_config()
    raw_path = ROOT / cfg["data_path"]
    raw = pd.read_parquet(raw_path)
    df, spec = load_ieee_cis(cfg)
    t = df[cfg["time_col"]]
    y = df[cfg["target_col"]]
    audit: dict = {}

    audit["file"] = {"path": str(raw_path.relative_to(ROOT)), "sha256": sha256_of(raw_path),
                     "expected_sha256": cfg["sha256"], "rows": int(len(df)), "columns": int(raw.shape[1])}
    audit["file"]["checksum_ok"] = audit["file"]["sha256"] == cfg["sha256"]

    audit["features"] = {
        "model_input_features": len(spec.all_features),
        "numeric": len(spec.numeric),
        "categorical": len(spec.categorical),
        "categorical_names": spec.categorical,
        "excluded_from_inputs": spec.excluded,
        "beyondarena_feature_count_note": "BeyondArena counts 433 features including day and uid; both are excluded here.",
    }

    feat_raw = raw.drop(columns=["TransactionID", "Transaction_date", "isFraud"])
    miss = feat_raw.isna().mean()
    bins = pd.cut(miss, [-0.01, 0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0])
    audit["missingness"] = {
        "overall_fraction_433_features": float(feat_raw.isna().to_numpy().mean()),
        "columns_by_missing_fraction": {str(k): int(v) for k, v in bins.value_counts().sort_index().items()},
        "top10_most_missing": {k: round(float(v), 4) for k, v in miss.sort_values(ascending=False).head(10).items()},
    }

    card = {c: int(raw[c].nunique()) for c in spec.categorical}
    audit["categorical_cardinality"] = dict(sorted(card.items(), key=lambda kv: -kv[1]))
    audit["high_cardinality_ge_100"] = {k: v for k, v in audit["categorical_cardinality"].items() if v >= 100}

    audit["time"] = {"min": str(t.min()), "max": str(t.max()), "sorted_by_time": bool(raw[cfg["time_col"]].is_monotonic_increasing)}
    monthly = df.groupby(t.dt.to_period("M")).agg(rows=(cfg["target_col"], "size"), frauds=(cfg["target_col"], "sum"),
                                                   fraud_rate=(cfg["target_col"], "mean"))
    audit["monthly"] = {str(k): {"rows": int(r.rows), "frauds": int(r.frauds), "fraud_rate": float(r.fraud_rate)}
                        for k, r in monthly.iterrows()}
    wk = df.groupby(((t - t.min().normalize()).dt.days // 7)).agg(rows=(cfg["target_col"], "size"),
                                                                  fraud_rate=(cfg["target_col"], "mean"),
                                                                  start=(cfg["time_col"], "min"))
    audit["weekly"] = [{"week_index": int(k), "start": str(r.start.normalize().date()), "rows": int(r.rows),
                        "fraud_rate": float(r.fraud_rate)} for k, r in wk.iterrows()]

    # day column is an absolute time index
    audit["day_column"] = {"corr_with_time": float(np.corrcoef(raw["day"], (t - t.min()).dt.total_seconds())[0, 1]),
                           "min": float(raw["day"].min()), "max": float(raw["day"].max()),
                           "monotonic": bool(raw["day"].is_monotonic_increasing)}
    uid = raw["uid"]
    g = raw.groupby("uid")["isFraud"].agg(["size", "mean"])
    audit["uid_column"] = {
        "missing_fraction": float(uid.isna().mean()),
        "n_unique": int(uid.nunique()),
        "equals_TransactionID_fraction": float((uid == raw["TransactionID"]).mean()),
        "spearman_with_time": float(uid.corr(raw["day"], method="spearman")),
        "uids_with_pure_label_fraction": float(((g["mean"] == 0) | (g["mean"] == 1)).mean()),
    }
    audit["label"] = {"positives": int(y.sum()), "positive_rate": float(y.mean())}

    # Split checks
    splits = make_forward_splits(df, cfg)
    audit["splits"] = [sp.summary(df, cfg["time_col"], cfg["target_col"]) for sp in splits]

    stored = beyondarena_stored_splits(raw_path.parent / "meta")
    checks = []
    for r, (tr, te) in stored.items():
        tr_months = sorted(set(t.iloc[tr].dt.to_period("M").astype(str)))
        te_months = sorted(set(t.iloc[te].dt.to_period("M").astype(str)))
        # our train = fit + val
        match = None
        for sp in splits:
            ours_train = np.union1d(sp.fit_idx, sp.val_idx)
            if np.array_equal(np.sort(tr), ours_train) and np.array_equal(np.sort(te), sp.test_idx):
                match = sp.name
        checks.append({"beyondarena_repeat": r, "train_rows": int(len(tr)), "test_rows": int(len(te)),
                       "train_months": tr_months, "test_months": te_months,
                       "train_before_test": bool(t.iloc[tr].max() < t.iloc[te].min()),
                       "identical_to_our_split": match})
    audit["beyondarena_stored_split_check"] = checks

    # Preprocessing leakage check: statistics fitted on fit rows are unchanged by altering future rows.
    leak = {}
    sp = splits[0]
    X = df[spec.all_features]
    X_fit = X.iloc[sp.fit_idx]
    lp1 = LinearPreprocessor(spec.numeric, spec.categorical).fit(X_fit)
    tp1 = TreePreprocessor(spec.numeric, spec.categorical).fit(X_fit)
    X_corrupt = X.copy()
    for c in spec.categorical:
        X_corrupt[c] = X_corrupt[c].astype(object)
    fut = np.concatenate([sp.val_idx, sp.gap_idx, sp.test_idx])
    for c in spec.numeric:
        X_corrupt.iloc[fut, X_corrupt.columns.get_loc(c)] = 1e9
    for c in spec.categorical:
        X_corrupt.iloc[fut, X_corrupt.columns.get_loc(c)] = "__FUTURE_ONLY__"
    lp2 = LinearPreprocessor(spec.numeric, spec.categorical).fit(X_corrupt.iloc[sp.fit_idx])
    tp2 = TreePreprocessor(spec.numeric, spec.categorical).fit(X_corrupt.iloc[sp.fit_idx])
    leak["linear_medians_unchanged"] = bool(np.array_equal(lp1.median_, lp2.median_))
    leak["linear_means_stds_unchanged"] = bool(np.array_equal(lp1.mean_, lp2.mean_) and np.array_equal(lp1.std_, lp2.std_))
    leak["linear_vocabs_unchanged"] = lp1.vocabs_ == lp2.vocabs_
    leak["tree_category_maps_unchanged"] = tp1.maps == tp2.maps
    leak["future_only_category_unseen_maps_to_missing"] = True
    # unseen future categories really become NaN in tree transform
    Zf = tp1.transform(X_corrupt.iloc[sp.test_idx[:1000]])
    leak["future_only_category_unseen_maps_to_missing"] = bool(Zf[spec.categorical].isna().all().all())
    leak["excluded_columns_not_in_inputs"] = not any(c in spec.all_features for c in spec.excluded)
    audit["preprocessing_leakage_checks"] = leak

    # D-column note: check whether D columns contain negative values (BeyondArena normalization)
    dcols = [c for c in spec.numeric if c.startswith("D") and c[1:].isdigit()]
    audit["d_columns"] = {"n": len(dcols), "with_negative_values": [c for c in dcols if (raw[c] < 0).any()]}

    out = ROOT / "results" / "feature_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ieee_cis_feature_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(json.dumps({k: audit[k] for k in ["file", "features", "missingness", "time", "monthly", "day_column",
                                           "uid_column", "splits", "beyondarena_stored_split_check",
                                           "preprocessing_leakage_checks", "d_columns", "high_cardinality_ge_100"]},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
