"""Model wrappers with a common fit/predict_proba interface.

Every preprocessor is fit on the fitting rows only (past data), never on the
validation or test windows.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING_LEVEL = "__MISSING__"


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


# ------------------------------------------------------------------ preprocessors

class TreePreprocessor:
    """Categoricals -> integer codes from the fitting data; unseen/missing -> NaN. Numerics keep NaN."""

    def __init__(self, numeric, categorical):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.maps: dict[str, dict] = {}

    def fit(self, X: pd.DataFrame):
        for c in self.categorical:
            vals = pd.unique(X[c].dropna())
            self.maps[c] = {str(v): i for i, v in enumerate(sorted(map(str, vals)))}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.numeric:
            out[c] = X[c].to_numpy(dtype=np.float64)
        for c in self.categorical:
            m = self.maps[c]
            out[c] = np.fromiter((np.nan if _is_missing(v) else m.get(str(v), np.nan) for v in X[c]),
                                 dtype=np.float64, count=len(X))
        return pd.DataFrame(out, index=X.index)

    @property
    def cat_names(self):
        return list(self.categorical)


class LinearPreprocessor:
    """Median imputation + standardisation + missing indicators for numerics; one-hot for categoricals.

    All statistics and category vocabularies come from the fitting rows only.
    Unseen categories map to the missing level.
    """

    def __init__(self, numeric, categorical):
        self.numeric = list(numeric)
        self.categorical = list(categorical)

    def fit(self, X: pd.DataFrame):
        num = X[self.numeric].to_numpy(dtype=np.float64)
        med = np.nanmedian(num, axis=0) if len(num) else np.zeros(num.shape[1])
        self.median_ = np.where(np.isnan(med), 0.0, med)
        self.miss_cols_ = np.isnan(num).any(axis=0)
        filled = np.where(np.isnan(num), self.median_, num)
        self.mean_ = filled.mean(axis=0)
        self.std_ = filled.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self.vocabs_ = {}
        for c in self.categorical:
            vals = sorted(map(str, pd.unique(X[c].dropna())))
            self.vocabs_[c] = {v: i for i, v in enumerate([MISSING_LEVEL] + vals)}
        return self

    def transform(self, X: pd.DataFrame):
        from scipy import sparse
        n = len(X)
        num = X[self.numeric].to_numpy(dtype=np.float64)
        miss = np.isnan(num)
        filled = np.where(miss, self.median_, num)
        z = (filled - self.mean_) / self.std_
        # Store only non-zero standardized values: standardized imputed numerics are dense,
        # and a dense float64 CSR plus hstack copies exceeded the box memory (OOM at ~12 GB).
        z = z.astype(np.float32)
        zr, zc = np.nonzero(z)
        parts = [sparse.csr_matrix((z[zr, zc], (zr, zc)), shape=z.shape, dtype=np.float32)]
        del filled, num
        if self.miss_cols_.any():
            parts.append(sparse.csr_matrix(miss[:, self.miss_cols_].astype(np.float32)))
        rows, cols = [], []
        offset = 0
        for c in self.categorical:
            vocab = self.vocabs_[c]
            idx = np.fromiter((0 if _is_missing(v) else vocab.get(str(v), 0) for v in X[c]), dtype=np.int64, count=n)
            rows.append(np.arange(n))
            cols.append(idx + offset)
            offset += len(vocab)
        if rows:
            r = np.concatenate(rows)
            cc = np.concatenate(cols)
            parts.append(sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, cc)), shape=(n, offset)))
        return sparse.hstack(parts, format="csr")


class NativeCategoricalPreprocessor(TreePreprocessor):
    """For CatBoost / TFMs: categoricals as strings with explicit missing level."""

    def transform_native(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in self.numeric:
            out[c] = X[c].to_numpy(dtype=np.float64)
        for c in self.categorical:
            out[c] = [MISSING_LEVEL if _is_missing(v) else str(v) for v in X[c]]
        return out


# ------------------------------------------------------------------ models

@dataclass
class FitInfo:
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    extra: dict = field(default_factory=dict)


class BaseModel:
    name = "base"

    def __init__(self, numeric, categorical, seed: int = 0, params: dict | None = None):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.seed = seed
        self.params = dict(params or {})
        self.info = FitInfo()

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError


class LogisticRegressionModel(BaseModel):
    name = "logreg"

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        t0 = time.perf_counter()
        self.pre_ = LinearPreprocessor(self.numeric, self.categorical).fit(X)
        Z = self.pre_.transform(X)
        C = float(self.params.get("C", 1.0))
        self.clf_ = LogisticRegression(C=C, solver="lbfgs", max_iter=int(self.params.get("max_iter", 3000)),
                                       random_state=self.seed)
        self.clf_.fit(Z, np.asarray(y))
        self.info.fit_seconds = time.perf_counter() - t0
        self.info.extra["n_iter"] = int(np.max(self.clf_.n_iter_))
        return self

    def predict_proba(self, X):
        t0 = time.perf_counter()
        p = self.clf_.predict_proba(self.pre_.transform(X))[:, 1]
        self.info.predict_seconds = time.perf_counter() - t0
        return p


class LightGBMModel(BaseModel):
    name = "lightgbm"

    def fit(self, X, y, X_val=None, y_val=None, early_stopping_rounds: int | None = None):
        import lightgbm as lgb
        t0 = time.perf_counter()
        self.pre_ = TreePreprocessor(self.numeric, self.categorical).fit(X)
        Z = self.pre_.transform(X)
        params = dict(self.params)
        params.pop("n_jobs", None)
        n_estimators = int(params.pop("n_estimators", 1000))
        params.setdefault("learning_rate", 0.05)
        params.setdefault("num_leaves", 63)
        params.update(random_state=self.seed, n_jobs=os.cpu_count() or 1, verbose=-1)
        self.clf_ = lgb.LGBMClassifier(n_estimators=n_estimators, **params)
        kw = {"categorical_feature": self.pre_.cat_names}
        if X_val is not None and early_stopping_rounds:
            kw["eval_set"] = [(self.pre_.transform(X_val), y_val)]
            kw["eval_metric"] = "auc"
            kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self.clf_.fit(Z, np.asarray(y), **kw)
        self.best_iteration_ = getattr(self.clf_, "best_iteration_", None) or n_estimators
        self.info.fit_seconds = time.perf_counter() - t0
        self.info.extra["best_iteration"] = int(self.best_iteration_)
        return self

    def predict_proba(self, X):
        t0 = time.perf_counter()
        p = self.clf_.predict_proba(self.pre_.transform(X))[:, 1]
        self.info.predict_seconds = time.perf_counter() - t0
        return p


class XGBoostModel(BaseModel):
    name = "xgboost"

    def fit(self, X, y, X_val=None, y_val=None, early_stopping_rounds: int | None = None):
        import xgboost as xgb
        t0 = time.perf_counter()
        self.pre_ = TreePreprocessor(self.numeric, self.categorical).fit(X)
        Z = self.pre_.transform(X)
        params = dict(self.params)
        n_estimators = int(params.pop("n_estimators", 1000))
        params.setdefault("learning_rate", 0.05)
        params.setdefault("max_depth", 6)
        params.setdefault("tree_method", "hist")
        if X_val is not None and early_stopping_rounds:
            params["early_stopping_rounds"] = early_stopping_rounds
        self.clf_ = xgb.XGBClassifier(n_estimators=n_estimators, random_state=self.seed,
                                     n_jobs=os.cpu_count() or 1, eval_metric="auc", **params)
        kw = {}
        if X_val is not None and early_stopping_rounds:
            kw["eval_set"] = [(self.pre_.transform(X_val), y_val)]
            kw["verbose"] = False
        self.clf_.fit(Z, np.asarray(y), **kw)
        bi = getattr(self.clf_, "best_iteration", None)
        self.best_iteration_ = (bi + 1) if bi is not None else n_estimators
        self.info.fit_seconds = time.perf_counter() - t0
        self.info.extra["best_iteration"] = int(self.best_iteration_)
        return self

    def predict_proba(self, X):
        t0 = time.perf_counter()
        p = self.clf_.predict_proba(self.pre_.transform(X))[:, 1]
        self.info.predict_seconds = time.perf_counter() - t0
        return p


class CatBoostModel(BaseModel):
    name = "catboost"

    def fit(self, X, y, X_val=None, y_val=None, early_stopping_rounds: int | None = None):
        from catboost import CatBoostClassifier, Pool
        t0 = time.perf_counter()
        self.pre_ = NativeCategoricalPreprocessor(self.numeric, self.categorical).fit(X)
        Z = self.pre_.transform_native(X)
        params = dict(self.params)
        iterations = int(params.pop("iterations", 2000))
        params.setdefault("learning_rate", 0.05)
        self.clf_ = CatBoostClassifier(iterations=iterations, random_seed=self.seed, eval_metric="AUC",
                                       verbose=False, thread_count=os.cpu_count() or 1,
                                       allow_writing_files=False, **params)
        train_pool = Pool(Z, np.asarray(y), cat_features=self.categorical)
        if X_val is not None and early_stopping_rounds:
            vp = Pool(self.pre_.transform_native(X_val), np.asarray(y_val), cat_features=self.categorical)
            self.clf_.fit(train_pool, eval_set=vp, early_stopping_rounds=early_stopping_rounds)
        else:
            self.clf_.fit(train_pool)
        bi = self.clf_.get_best_iteration()
        self.best_iteration_ = (bi + 1) if bi is not None and bi >= 0 else iterations
        self.info.fit_seconds = time.perf_counter() - t0
        self.info.extra["best_iteration"] = int(self.best_iteration_)
        return self

    def predict_proba(self, X):
        t0 = time.perf_counter()
        p = self.clf_.predict_proba(self.pre_.transform_native(X))[:, 1]
        self.info.predict_seconds = time.perf_counter() - t0
        return p


# ------------------------------------------------------------------ TFM scaffolds

class _TFMBase(BaseModel):
    """Shared scaffolding for in-context tabular foundation models.

    TFMs take a labeled context (the most recent tfm_context_rows labeled rows
    before the prediction window in the protocol's primary setting) and predict
    query rows. Categoricals are passed as strings; the TFM package does its own
    encoding. No TFM has been run in the Week 1 CPU pilot.
    """

    def _frame(self, X):
        return self.pre_.transform_native(X)

    def _build(self):
        raise NotImplementedError

    def fit(self, X, y):
        t0 = time.perf_counter()
        self.pre_ = NativeCategoricalPreprocessor(self.numeric, self.categorical).fit(X)
        self.clf_ = self._build()
        self.clf_.fit(self._frame(X), np.asarray(y))
        self.info.fit_seconds = time.perf_counter() - t0
        return self

    def predict_proba(self, X):
        t0 = time.perf_counter()
        p = np.asarray(self.clf_.predict_proba(self._frame(X)))[:, 1]
        self.info.predict_seconds = time.perf_counter() - t0
        return p


class TabPFN35Model(_TFMBase):
    name = "tabpfn_3_5"

    def _build(self):
        from tabpfn import TabPFNClassifier  # tabpfn 10.5.0; needs TABPFN_TOKEN on headless machines
        return TabPFNClassifier(random_state=self.seed, **dict(self.params))


class TabICLv2Model(_TFMBase):
    name = "tabicl_v2"

    def _build(self):
        from tabicl import TabICLClassifier  # tabicl 2.2.1, checkpoint tabicl-classifier-v2-20260212.ckpt
        return TabICLClassifier(random_state=self.seed, **dict(self.params))


class TabDPTModel(_TFMBase):
    name = "tabdpt_1_3"

    def _build(self):
        from tabdpt import TabDPTClassifier  # tabdpt 1.3.2; max 128 features
        params = {k: v for k, v in self.params.items() if k != "context_size"}
        return TabDPTClassifier(**params)

    def predict_proba(self, X):
        t0 = time.perf_counter()
        ctx = self.params.get("context_size")
        kw = {"context_size": int(ctx)} if ctx else {}
        p = np.asarray(self.clf_.predict_proba(self._frame(X), **kw))[:, 1]
        self.info.predict_seconds = time.perf_counter() - t0
        return p


MODEL_REGISTRY = {
    "logreg": LogisticRegressionModel,
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "catboost": CatBoostModel,
    "tabpfn_3_5": TabPFN35Model,
    "tabicl_v2": TabICLv2Model,
    "tabdpt_1_3": TabDPTModel,
}
