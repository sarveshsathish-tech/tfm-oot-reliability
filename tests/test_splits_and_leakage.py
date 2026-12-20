import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ieee_cis import (  # noqa: E402
    TemporalSplit, assert_split_integrity, beyondarena_stored_splits, load_config, load_ieee_cis,
    make_forward_splits, weekly_windows,
)
from src.models.wrappers import LinearPreprocessor, NativeCategoricalPreprocessor, TreePreprocessor  # noqa: E402

DATA = ROOT / "data" / "raw" / "ieee_fraud_detection" / "dataset.parquet"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="IEEE-CIS parquet not downloaded")


@pytest.fixture(scope="module")
def loaded():
    cfg = load_config()
    df, spec = load_ieee_cis(cfg)
    return cfg, df, spec


def test_integrity_rejects_overlap():
    df = pd.DataFrame({"Transaction_date": pd.date_range("2018-01-01", periods=10, freq="D")})
    cfg = {"time_col": "Transaction_date"}
    bad = TemporalSplit("bad", np.arange(0, 6), np.arange(5, 7), np.arange(7, 8), np.arange(8, 10))
    with pytest.raises(AssertionError):
        assert_split_integrity(df, bad, cfg)


def test_integrity_rejects_future_in_train():
    df = pd.DataFrame({"Transaction_date": pd.date_range("2018-01-01", periods=10, freq="D")})
    cfg = {"time_col": "Transaction_date"}
    bad = TemporalSplit("bad", np.arange(6, 8), np.arange(0, 3), np.arange(3, 5), np.arange(8, 10))
    with pytest.raises(AssertionError):
        assert_split_integrity(df, bad, cfg)


def test_integrity_accepts_clean():
    df = pd.DataFrame({"Transaction_date": pd.date_range("2018-01-01", periods=10, freq="D")})
    cfg = {"time_col": "Transaction_date"}
    ok = TemporalSplit("ok", np.arange(0, 4), np.arange(4, 6), np.arange(6, 8), np.arange(8, 10))
    assert_split_integrity(df, ok, cfg)


@needs_data
def test_ieee_shape_and_features(loaded):
    cfg, df, spec = loaded
    assert len(df) == 590540
    assert len(spec.numeric) == 382
    assert len(spec.categorical) == 49
    for c in ["TransactionID", "Transaction_date", "day", "uid", "isFraud"]:
        assert c not in spec.all_features


@needs_data
def test_forward_splits_match_beyondarena_and_are_chronological(loaded):
    cfg, df, spec = loaded
    splits = make_forward_splits(df, cfg)  # asserts integrity internally
    stored = beyondarena_stored_splits(DATA.parent / "meta")
    ours = {sp.name: (np.union1d(sp.fit_idx, sp.val_idx), sp.test_idx) for sp in splits}
    matched = 0
    for _, (tr, te) in stored.items():
        for name, (otr, ote) in ours.items():
            if np.array_equal(np.sort(tr), otr) and np.array_equal(np.sort(te), ote):
                matched += 1
    assert matched == 3
    t = df[cfg["time_col"]]
    for sp in splits:
        assert t.iloc[sp.fit_idx].max() < t.iloc[sp.val_idx].min()
        assert t.iloc[sp.val_idx].max() < t.iloc[sp.gap_idx].min()
        assert t.iloc[sp.gap_idx].max() < t.iloc[sp.test_idx].min()
        # one full calendar month gap between validation end and test start
        assert (t.iloc[sp.test_idx].min().to_period("M") - t.iloc[sp.val_idx].max().to_period("M")).n == 2
    assert [len(sp.test_idx) for sp in splits] == [101632, 83655, 89326]


@needs_data
def test_preprocessors_fit_on_past_only(loaded):
    cfg, df, spec = loaded
    sp = make_forward_splits(df, cfg)[0]
    X = df[spec.all_features]
    fut = np.concatenate([sp.val_idx, sp.gap_idx, sp.test_idx])
    Xc = X.copy()
    for c in spec.categorical:
        Xc[c] = Xc[c].astype(object)
    for c in spec.numeric:
        Xc.iloc[fut, Xc.columns.get_loc(c)] = 1e9
    for c in spec.categorical:
        Xc.iloc[fut, Xc.columns.get_loc(c)] = "__FUTURE_ONLY__"
    a = LinearPreprocessor(spec.numeric, spec.categorical).fit(X.iloc[sp.fit_idx])
    b = LinearPreprocessor(spec.numeric, spec.categorical).fit(Xc.iloc[sp.fit_idx])
    assert np.array_equal(a.median_, b.median_) and a.vocabs_ == b.vocabs_
    ta = TreePreprocessor(spec.numeric, spec.categorical).fit(X.iloc[sp.fit_idx])
    tb = TreePreprocessor(spec.numeric, spec.categorical).fit(Xc.iloc[sp.fit_idx])
    assert ta.maps == tb.maps
    Z = ta.transform(Xc.iloc[sp.test_idx[:500]])
    assert Z[spec.categorical].isna().all().all()
    N = NativeCategoricalPreprocessor(spec.numeric, spec.categorical).fit(X.iloc[sp.fit_idx])
    Zn = N.transform_native(X.iloc[sp.test_idx[:500]])
    assert not Zn[spec.categorical].isna().any().any()


@needs_data
def test_weekly_windows_cover_range(loaded):
    cfg, df, spec = loaded
    w = weekly_windows(df, cfg, "2018-03-01", "2018-04-01")
    assert w[0][0] == pd.Timestamp("2018-03-01")
    assert w[-1][1] == pd.Timestamp("2018-04-01")
    assert all(b[0] == a[1] for a, b in zip(w, w[1:]))
