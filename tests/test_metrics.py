import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import metrics as M  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(size=n)
    p_true = 1 / (1 + np.exp(-(-2.5 + 1.5 * x)))
    y = (rng.uniform(size=n) < p_true).astype(int)
    return rng, x, p_true, y


def test_perfect_and_constant_scores(data):
    _, _, p_true, y = data
    assert M.roc_auc(y, y) == 1.0
    assert M.pr_auc(y, y) == 1.0
    assert M.brier(y, y) == 0.0
    const = np.full(len(y), y.mean())
    assert M.roc_auc(y, const) == 0.5
    assert M.brier(y, const) == pytest.approx(np.mean((y.mean() - y) ** 2))


def test_brier_and_logloss_manual():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.8, 0.4, 0.3])
    assert M.brier(y, p) == pytest.approx(np.mean((p - y) ** 2))
    manual = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert M.log_loss(y, p) == pytest.approx(manual)
    # clipping protects log(0)
    assert np.isfinite(M.log_loss(np.array([1, 0]), np.array([0.0, 1.0])))


def test_ece_zero_when_calibrated_and_positive_when_shifted(data):
    _, _, p_true, y = data
    e_cal = M.ece_equal_mass(y, p_true, 15)
    p_over = np.clip(p_true * 2.0, 0, 1)
    e_over = M.ece_equal_mass(y, p_over, 15)
    assert e_cal < 0.01
    assert e_over > e_cal + 0.02


def test_ece_equal_mass_manual():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.9])
    # 2 equal-mass bins: [0.1, 0.2] acc 0 conf 0.15; [0.3, 0.9] acc 1 conf 0.6
    assert M.ece_equal_mass(y, p, 2) == pytest.approx(0.5 * 0.15 + 0.5 * 0.4)


def test_calibration_slope_recovers_truth(data):
    _, _, p_true, y = data
    slope, intercept = M.calibration_slope_intercept(y, p_true)
    assert slope == pytest.approx(1.0, abs=0.08)
    assert intercept == pytest.approx(0.0, abs=0.08)


def test_calibration_slope_detects_overconfidence(data):
    _, _, p_true, y = data
    logit = np.log(p_true / (1 - p_true))
    p_sharp = 1 / (1 + np.exp(-2.0 * logit))  # logits doubled -> slope about 0.5
    slope, _ = M.calibration_slope_intercept(y, p_sharp)
    assert slope == pytest.approx(0.5, abs=0.06)


def test_calibration_matches_sklearn(data):
    _, _, p_true, y = data
    logit = np.log(p_true / (1 - p_true)) * 1.3 - 0.4
    p = 1 / (1 + np.exp(-logit))
    slope, intercept = M.calibration_slope_intercept(y, p)
    x = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000).fit(x, y)
    assert slope == pytest.approx(float(lr.coef_[0, 0]), rel=1e-3)
    assert intercept == pytest.approx(float(lr.intercept_[0]), abs=1e-3)


def test_decision_cost_manual():
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.05])
    # threshold 0.5: flags rows 0 (TP) and 1 (FP); FN = row 2
    c = M.confusion_at_threshold(y, p, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 2)
    assert M.decision_cost(y, p, 0.5, c_fp=1, c_fn=10) == pytest.approx((1 + 10) / 5)


def test_cost_threshold_matches_bruteforce(data):
    _, _, p_true, y = data
    rng = np.random.default_rng(1)
    p = np.clip(p_true + rng.normal(0, 0.05, len(y)), 0, 1)
    t = M.select_cost_threshold(y, p, 1, 10)
    best = min(M.decision_cost(y, p, tt, 1, 10) for tt in np.unique(np.concatenate([p, [np.inf]])))
    assert M.decision_cost(y, p, t, 1, 10) == pytest.approx(best)
    # asymmetric costs: with c_fn = 10 the optimal threshold is near 1/11 for calibrated scores
    assert t < 0.2


def test_review_rate_threshold(data):
    _, _, p_true, _ = data
    t = M.select_review_rate_threshold(p_true, 0.05)
    rate = np.mean(p_true >= t)
    assert rate == pytest.approx(0.05, abs=0.002)


def test_aurc_manual():
    # threshold 0.5; confidence = |p - 0.5|
    y = np.array([1, 0, 0, 1])
    p = np.array([0.95, 0.05, 0.6, 0.45])
    # errors: row0 ok, row1 ok, row2 wrong (flagged 0), row3 wrong (not flagged 1)
    # confidence order: row0 (0.45), row1 (0.45) tie -> stable keeps row0 first, then row2 (0.1), row3 (0.05)
    # risks: 0, 0, 1/3, 2/4
    assert M.aurc(y, p, 0.5) == pytest.approx(np.mean([0, 0, 1 / 3, 0.5]))


def test_aurc_perfect_confidence_is_zero():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.99, 0.98, 0.01, 0.02])
    assert M.aurc(y, p, 0.5) == 0.0


def test_invalid_predictions_raise():
    with pytest.raises(ValueError):
        M.brier([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError):
        M.brier([0, 1], [0.2, np.nan])


def test_paired_block_bootstrap_pairs_models(data):
    import pandas as pd
    _, _, p_true, y = data
    times = pd.date_range("2018-03-01", periods=len(y), freq="2min")
    preds = {"a": p_true, "b": p_true.copy()}
    out = M.paired_block_bootstrap(times, M.roc_auc, preds, y, n_replicates=200)
    d = out["paired_diff"]["a - b"]
    assert d["estimate"] == 0.0 and d["ci_low"] == 0.0 and d["ci_high"] == 0.0
    ci = out["models"]["a"]
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    assert out["n_blocks"] == 4  # 20000 rows x 2 min = 27.8 days, four 7-day blocks


def test_time_blocks_week():
    import pandas as pd
    times = pd.to_datetime(["2018-03-01 00:00", "2018-03-07 23:59", "2018-03-08 00:00", "2018-03-31"], format="mixed")
    b = M.make_time_blocks(times, "week")
    assert list(b) == [0, 0, 1, 4]
