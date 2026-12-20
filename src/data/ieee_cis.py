"""IEEE-CIS Fraud loader, feature typing, and leakage-safe temporal splits.

Source: TabArena/BeyondArena `ieee_fraud_detection` parquet (Beyond IID, arXiv 2606.30410),
derived from the Kaggle IEEE-CIS Fraud Detection competition.

Split semantics (BeyondArena experiment metadata): three forward splits, each using one of
the last three months as the test set, preceded by a one-month planning gap, with all earlier
rows as training data.

Pilot threshold protocol: the most recent labeled month inside the training data is the
"past validation window" used only to choose decision thresholds. Models are fit on training
rows strictly before that month, so the threshold window is out-of-sample for the model and
lies strictly before the planning gap and the test month.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "ieee_cis.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class FeatureSpec:
    numeric: list[str]
    categorical: list[str]
    excluded: list[str]

    @property
    def all_features(self) -> list[str]:
        return self.numeric + self.categorical


def beyondarena_declared_categoricals(meta_dir: Path) -> set[str]:
    files = sorted(Path(meta_dir).glob("*dtypes.json"))
    if not files:
        return set()
    d = json.loads(files[0].read_text())
    return {k for k, v in d.items() if v == "category"}


def load_ieee_cis(cfg: dict) -> tuple[pd.DataFrame, FeatureSpec]:
    path = ROOT / cfg["data_path"]
    df = pd.read_parquet(path)
    df = df.sort_values([cfg["time_col"], "TransactionID"], kind="mergesort").reset_index(drop=True)
    declared = beyondarena_declared_categoricals(path.parent / "meta")
    excluded = list(cfg["exclude_cols"]) + [cfg["target_col"]]
    feats = [c for c in df.columns if c not in excluded]
    categorical, numeric = [], []
    for c in feats:
        if c in declared or str(df[c].dtype) == "category":
            categorical.append(c)
        else:
            numeric.append(c)
    # Represent declared categoricals as strings with an explicit missing level decided later.
    for c in categorical:
        s = df[c]
        if str(s.dtype) != "category":
            # numeric-coded categories: keep integral codes stable as strings
            s = s.map(lambda v: None if pd.isna(v) else (str(int(v)) if float(v).is_integer() else str(v)))
        else:
            s = s.astype(object).where(s.notna(), None)
        # category dtype keeps memory low (object strings pushed RSS past 12 GB and hit the OOM killer)
        df[c] = pd.Series(s, index=df.index, dtype=object).astype("category")
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    return df, FeatureSpec(numeric=numeric, categorical=categorical, excluded=excluded)


@dataclass
class TemporalSplit:
    name: str
    fit_idx: np.ndarray
    val_idx: np.ndarray
    gap_idx: np.ndarray
    test_idx: np.ndarray

    def summary(self, df: pd.DataFrame, time_col: str, target: str) -> dict:
        out = {"split": self.name}
        for part in ("fit", "val", "gap", "test"):
            idx = getattr(self, f"{part}_idx")
            t = df[time_col].iloc[idx]
            out[f"{part}_rows"] = int(len(idx))
            out[f"{part}_start"] = str(t.min()) if len(idx) else None
            out[f"{part}_end"] = str(t.max()) if len(idx) else None
            out[f"{part}_pos_rate"] = float(df[target].iloc[idx].mean()) if len(idx) else None
        return out


def _range_idx(t: pd.Series, start, end) -> np.ndarray:
    m = np.ones(len(t), dtype=bool)
    if start is not None:
        m &= (t >= pd.Timestamp(start)).to_numpy()
    if end is not None:
        m &= (t < pd.Timestamp(end)).to_numpy()
    return np.flatnonzero(m)


def make_forward_splits(df: pd.DataFrame, cfg: dict) -> list[TemporalSplit]:
    t = df[cfg["time_col"]]
    splits = []
    for s in cfg["splits"]:
        train_end = pd.Timestamp(s["train_end"])
        val_start = pd.Timestamp(s["val_start"])
        fit_idx = _range_idx(t, None, val_start)
        val_idx = _range_idx(t, val_start, train_end)
        gap_idx = _range_idx(t, *s["gap"])
        test_idx = _range_idx(t, *s["test"])
        sp = TemporalSplit(s["name"], fit_idx, val_idx, gap_idx, test_idx)
        assert_split_integrity(df, sp, cfg)
        splits.append(sp)
    return splits


def assert_split_integrity(df: pd.DataFrame, sp: TemporalSplit, cfg: dict) -> None:
    """Raise AssertionError on any index overlap or chronological violation."""
    t = df[cfg["time_col"]]
    parts = {"fit": sp.fit_idx, "val": sp.val_idx, "gap": sp.gap_idx, "test": sp.test_idx}
    names = list(parts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = np.intersect1d(parts[names[i]], parts[names[j]])
            assert overlap.size == 0, f"{sp.name}: {names[i]} and {names[j]} share {overlap.size} rows"
    order = ["fit", "val", "gap", "test"]
    for a, b in zip(order, order[1:]):
        if len(parts[a]) and len(parts[b]):
            assert t.iloc[parts[a]].max() < t.iloc[parts[b]].min(), f"{sp.name}: {a} not strictly before {b}"
    # Date-level disjointness: no calendar day appears in two parts.
    days = {k: set(t.iloc[v].dt.normalize().unique()) for k, v in parts.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (days[names[i]] & days[names[j]]), f"{sp.name}: {names[i]} and {names[j]} share a calendar day"


def beyondarena_stored_splits(meta_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    f = sorted(Path(meta_dir).glob("*experiment_metadata.predictive-ml-splits-mold-v1.json"))[0]
    sp = json.loads(f.read_text())["splits"]
    return {r: (np.asarray(folds["0"][0]), np.asarray(folds["0"][1])) for r, folds in sp.items()}


def weekly_windows(df: pd.DataFrame, cfg: dict, start, end) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Rolling weekly windows (protocol main design for IEEE-CIS), as [start, end) pairs."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    out = []
    while s < e:
        out.append((s, min(s + pd.Timedelta(days=7), e)))
        s = s + pd.Timedelta(days=7)
    return out
