"""Reliability metrics for probabilistic binary classifiers.

Conventions
-----------
* Positive class (1) is fraud / default. A decision flags a row when p >= threshold.
* Decision cost: Cost(t) = (c_fp * FP(t) + c_fn * FN(t)) / N.
* ECE: adaptive equal-mass binning with 15 bins (protocol).
* Calibration slope and intercept: logistic recalibration
  logit P(y=1) = a + b * logit(p), fit on the evaluation window (evaluation only).
* Selective prediction: confidence is the distance of p from the decision threshold.
  Rows are accepted from most to least confident; risk at coverage k is the
  thresholded 0/1 error rate among the k accepted rows; AURC averages risk over
  k = 1..N.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score

EPS_CLIP = 1e-6


def _check(y, p):
    y = np.asarray(y).astype(np.float64)
    p = np.asarray(p).astype(np.float64)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs p {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("predictions contain NaN or inf")
    if p.min() < 0 or p.max() > 1:
        raise ValueError("predictions must be probabilities in [0, 1]")
    return y, p


def roc_auc(y, p) -> float:
    y, p = _check(y, p)
    return float(roc_auc_score(y, p))


def pr_auc(y, p) -> float:
    """Average precision (area under the precision-recall curve, step-wise)."""
    y, p = _check(y, p)
    return float(average_precision_score(y, p))


def brier(y, p) -> float:
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2))


def log_loss(y, p, clip: float = EPS_CLIP) -> float:
    y, p = _check(y, p)
    pc = np.clip(p, clip, 1 - clip)
    return float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))


def ece_equal_mass(y, p, n_bins: int = 15) -> float:
    """Adaptive (equal-mass) expected calibration error.

    Rows are sorted by predicted probability and split into n_bins contiguous
    groups of as-equal-as-possible size. ECE = sum_b (n_b / N) |acc_b - conf_b|.
    """
    y, p = _check(y, p)
    n = len(y)
    order = np.argsort(p, kind="mergesort")
    ys, ps = y[order], p[order]
    bins = np.array_split(np.arange(n), n_bins)
    e = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        e += (len(b) / n) * abs(ys[b].mean() - ps[b].mean())
    return float(e)


def calibration_slope_intercept(y, p, clip: float = EPS_CLIP) -> tuple[float, float]:
    """Return (slope, intercept) of the logistic recalibration fit.

    Minimizes the Bernoulli negative log-likelihood of y ~ sigmoid(a + b * logit(p)).
    Perfect calibration gives slope 1 and intercept 0. Slope < 1 indicates
    over-extreme probabilities; intercept < 0 indicates over-prediction of risk.
    """
    y, p = _check(y, p)
    pc = np.clip(p, clip, 1 - clip)
    x = np.log(pc / (1 - pc))

    def nll(theta):
        a, b = theta
        z = a + b * x
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(theta):
        a, b = theta
        z = a + b * x
        r = 1.0 / (1.0 + np.exp(-z)) - y
        return np.array([r.sum(), np.sum(r * x)])

    res = minimize(nll, x0=np.array([0.0, 1.0]), jac=grad, method="BFGS")
    a, b = res.x
    return float(b), float(a)


# ---------------------------------------------------------------- decisions

def confusion_at_threshold(y, p, t: float) -> dict:
    y = np.asarray(y).astype(int)
    flag = np.asarray(p) >= t
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "flag_rate": float(flag.mean())}


def decision_cost(y, p, t: float, c_fp: float = 1.0, c_fn: float = 10.0) -> float:
    c = confusion_at_threshold(y, p, t)
    n = len(y)
    return float((c_fp * c["fp"] + c_fn * c["fn"]) / n)


def select_cost_threshold(y_val, p_val, c_fp: float = 1.0, c_fn: float = 10.0) -> float:
    """Threshold minimizing asymmetric cost on the past validation window.

    Candidate thresholds are the distinct validation scores plus +inf (flag nothing).
    Ties in cost are broken toward fewer flags.
    """
    y = np.asarray(y_val).astype(int)
    p = np.asarray(p_val).astype(float)
    n = len(y)
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp_k = np.concatenate([[0], np.cumsum(ys)])
    fp_k = np.concatenate([[0], np.cumsum(1 - ys)])
    total_pos = ys.sum()
    fn_k = total_pos - tp_k
    cost_k = (c_fp * fp_k + c_fn * fn_k) / n
    valid = np.ones(n + 1, dtype=bool)
    if n > 0:
        tie = np.zeros(n + 1, dtype=bool)
        tie[1:n] = ps[1:] == ps[:-1]
        valid &= ~tie
    cost_k = np.where(valid, cost_k, np.inf)
    best = np.min(cost_k)
    k = np.flatnonzero(cost_k == best).min()  # fewer flags
    if k == 0:
        return float(np.inf)
    return float(ps[k - 1])


def select_review_rate_threshold(p_val, review_rate: float = 0.05) -> float:
    """Threshold so that about review_rate of the past validation rows are flagged.

    Uses the (1 - review_rate) quantile of validation scores (higher interpolation);
    flagged means p >= threshold.
    """
    p = np.asarray(p_val).astype(float)
    return float(np.quantile(p, 1.0 - review_rate, method="higher"))


def risk_coverage_curve(y, p, t: float) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    err = ((p >= t).astype(int) != y).astype(float)
    conf = np.abs(p - t) if np.isfinite(t) else p.copy()
    order = np.argsort(-conf, kind="mergesort")
    e = err[order]
    k = np.arange(1, len(y) + 1)
    risk = np.cumsum(e) / k
    coverage = k / len(y)
    return coverage, risk


def aurc(y, p, t: float) -> float:
    _, risk = risk_coverage_curve(y, p, t)
    return float(np.mean(risk))


def evaluate_window(y, p, *, threshold_cost: float, threshold_review: float,
                    c_fp: float = 1.0, c_fn: float = 10.0, ece_bins: int = 15) -> dict:
    slope, intercept = calibration_slope_intercept(y, p)
    y_arr = np.asarray(y)
    out = {
        "n": int(len(y)),
        "prevalence": float(np.mean(y)),
        "mean_pred": float(np.mean(p)),
        "roc_auc": roc_auc(y, p),
        "pr_auc": pr_auc(y, p),
        "brier": brier(y, p),
        "log_loss": log_loss(y, p),
        "ece_15_equal_mass": ece_equal_mass(y, p, ece_bins),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "threshold_cost": float(threshold_cost),
        "cost_at_cost_threshold": decision_cost(y, p, threshold_cost, c_fp, c_fn),
        "flag_rate_at_cost_threshold": confusion_at_threshold(y, p, threshold_cost)["flag_rate"],
        "threshold_review": float(threshold_review),
        "cost_at_review_threshold": decision_cost(y, p, threshold_review, c_fp, c_fn),
        "review_rate_realized": confusion_at_threshold(y, p, threshold_review)["flag_rate"],
        "aurc_at_cost_threshold": aurc(y, p, threshold_cost),
        "cost_flag_none": float(c_fn * y_arr.mean()),
        "cost_flag_all": float(c_fp * (1 - y_arr.mean())),
    }
    return out


# ---------------------------------------------------------------- bootstrap

def make_time_blocks(times, freq: str = "week") -> np.ndarray:
    """Assign each row to a time block. freq='week' uses 7-day blocks from the first timestamp."""
    import pandas as pd
    t = pd.to_datetime(pd.Series(np.asarray(times)), format="mixed").reset_index(drop=True)
    if freq == "week":
        start = t.min().normalize()
        return ((t - start).dt.days // 7).to_numpy()
    if freq == "day":
        return t.dt.normalize().astype("int64").to_numpy()
    raise ValueError(freq)


def paired_block_bootstrap(times, metric_fn, preds: dict, y,
                           freq: str = "week", n_replicates: int = 2000, seed: int = 0,
                           alpha: float = 0.05) -> dict:
    """Paired block bootstrap over time blocks.

    The same resampled blocks are used for every model in preds, so differences
    between models are paired. metric_fn(y, p) -> float.
    Returns per-model percentile CIs and paired-difference CIs.
    """
    y = np.asarray(y)
    blocks = make_time_blocks(times, freq)
    uniq = np.unique(blocks)
    members = {b: np.flatnonzero(blocks == b) for b in uniq}
    rng = np.random.default_rng(seed)
    names = list(preds)
    samples = {m: np.empty(n_replicates) for m in names}
    for r in range(n_replicates):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[b] for b in chosen])
        for m in names:
            try:
                samples[m][r] = metric_fn(y[idx], np.asarray(preds[m])[idx])
            except ValueError:
                samples[m][r] = np.nan
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {"n_blocks": int(len(uniq)), "n_replicates": int(n_replicates), "models": {}, "paired_diff": {}}
    for m in names:
        s = samples[m][~np.isnan(samples[m])]
        out["models"][m] = {"estimate": float(metric_fn(y, np.asarray(preds[m]))),
                            "ci_low": float(np.percentile(s, lo_q)), "ci_high": float(np.percentile(s, hi_q))}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            d = samples[a] - samples[b]
            d = d[~np.isnan(d)]
            out["paired_diff"][f"{a} - {b}"] = {
                "estimate": float(metric_fn(y, np.asarray(preds[a])) - metric_fn(y, np.asarray(preds[b]))),
                "ci_low": float(np.percentile(d, lo_q)), "ci_high": float(np.percentile(d, hi_q))}
    return out
