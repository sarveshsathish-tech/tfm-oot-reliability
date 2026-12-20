# Out-of-Time Reliability of Tabular Foundation Models for Fraud and Credit Risk

Accuracy, calibration, threshold transfer, and selective prediction under temporal drift.

Status: Week 1 pilot complete on IEEE-CIS Fraud with CPU baselines (regularized logistic regression and tuned LightGBM). Tabular foundation models (TabPFN-3.5, TabICLv2, TabDPT) are scaffolded but have not been run yet. No TFM result is claimed anywhere in this repository.

## Motivation

Tabular foundation models (TFMs) such as TabPFN and TabICL increasingly match or beat gradient-boosted trees on tabular benchmarks, including credit risk, with little manual tuning. Most of those benchmarks score ranking on static or IID splits.

Fraud and credit systems act on probabilities, not only rankings. A score cutoff decides which transactions are declined or sent to manual review, and an expected-loss rule depends on the probability being honest. Fraud patterns and borrower populations change month to month. A model can keep ranking risky cases above safe ones while its probabilities drift, which quietly breaks a threshold that was tuned on past data.

## Research question

When models are fit on past data and evaluated on future windows, do TFMs that rank well out of time also keep calibrated probabilities, stable decision thresholds, and useful selective-prediction behavior, compared with tuned gradient boosting and logistic regression?

Pre-registered hypotheses, metrics, costs, and ablations are in [protocol/PROTOCOL.md](protocol/PROTOCOL.md).

## Evaluation design

### Chronological forward splits (IEEE-CIS pilot)

Each BeyondArena forward split uses one of the last three months as the test month, preceded by a one-month planning gap. Inside the training period, the most recent labeled month is held out as the past validation window used only to choose thresholds. Models are fit on rows before that month, so threshold selection is out-of-sample and strictly earlier than the gap and the test month.

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    axisFormat  %b %Y
    title IEEE-CIS forward splits (pilot)
    section Test Mar 2018
    Fit (Dec 2017)            :a1, 2017-12-01, 2018-01-01
    Past validation (Jan)     :a2, 2018-01-01, 2018-02-01
    Planning gap (Feb)        :a3, 2018-02-01, 2018-03-01
    Test (Mar)                :a4, 2018-03-01, 2018-04-01
    section Test Apr 2018
    Fit (Dec to Jan)          :b1, 2017-12-01, 2018-02-01
    Past validation (Feb)     :b2, 2018-02-01, 2018-03-01
    Planning gap (Mar)        :b3, 2018-03-01, 2018-04-01
    Test (Apr)                :b4, 2018-04-01, 2018-05-01
    section Test May 2018
    Fit (Dec to Feb)          :c1, 2017-12-01, 2018-03-01
    Past validation (Mar)     :c2, 2018-03-01, 2018-04-01
    Planning gap (Apr)        :c3, 2018-04-01, 2018-05-01
    Test (May)                :c4, 2018-05-01, 2018-06-01
```

The stored BeyondArena split indices were checked against these date-based splits and match exactly for all three splits.

### Leakage-free pipeline

```mermaid
flowchart LR
    A[BeyondArena IEEE-CIS parquet<br/>SHA-256 verified] --> B[Drop ID and time columns<br/>TransactionID, Transaction_date, day, uid]
    B --> C[Chronological split<br/>fit, past validation, gap, test]
    C --> D[Tune once on first origin<br/>fit Dec 2017, validate Jan 2018]
    D --> E[Fit preprocessing and model<br/>on fit rows only]
    E --> F[Predict past validation month<br/>in-time reference]
    E --> G[Predict future test month<br/>out-of-time]
    F --> H[Choose thresholds on validation<br/>min cost c_FN=10, c_FP=1<br/>and 5% review rate]
    H --> I[Apply frozen thresholds to test]
    F --> J[Reliability metrics<br/>ROC-AUC, PR-AUC, Brier, log-loss,<br/>equal-mass ECE, calibration slope]
    G --> J
    I --> K[Decision cost, realized review rate,<br/>risk-coverage AURC]
    J --> L[Paired weekly-block bootstrap<br/>2,000 replicates, 95% CI]
    K --> L
```

Leakage controls, verified by tests and the audit script:
- Preprocessing statistics (imputation medians, scaling, one-hot vocabularies, tree category maps) are fit on fit rows only. Corrupting all later rows leaves them unchanged.
- Categories seen only in later windows map to missing.
- Time, ID, `day` (an absolute day index, correlation 1.0 with the date), and `uid` (a client identifier correlated with time) are excluded from model inputs.
- Hyperparameters are chosen on the first origin only, never on a test month.

## Data

| Dataset | Source | Rows | Model inputs | Time range | Positive rate | Role |
|---|---|---|---|---|---|---|
| IEEE-CIS Fraud | TabArena/BeyondArena `ieee_fraud_detection` | 590,540 | 431 (382 numeric, 49 categorical) | 2017-12-01 to 2018-05-31 | 3.50% | Week 1 pilot |
| Lending Club | BeyondArena `lending_club` | 1,064,751 | 95 before dropping text columns | 2008-04 to 2016-12 | 19.56% | Week 2 |
| Home Credit stability | BeyondArena `home_credit_default_stability` | 1,224,927 | 710 | 2019-01-01 to 2020-10-05 | 3.10% | Week 2 |
| Bank Account Fraud, Base | Kaggle BAF suite | 1,000,000 | 30 | month 0 to 7 | 1.10% | Week 2 |

IEEE-CIS monthly fraud rates: 2.585% (2017-12), 4.002%, 4.007%, 3.954%, 3.381%, 3.486% (2018-05). Feature details and quirks are in [docs/ieee_cis_feature_audit.md](docs/ieee_cis_feature_audit.md).

IEEE-CIS is licensed for non-commercial purposes only, including academic research. Data files are downloaded by script and never committed.

## Models

| Model | Status in this repo | Notes |
|---|---|---|
| Regularized logistic regression | Run in pilot | Median imputation, standardization, missing indicators, one-hot categoricals. C chosen from 10 values by validation log-loss: C = 0.1. |
| LightGBM | Run in pilot | 50 random-search trials by validation ROC-AUC with early stopping. Best: lr 0.03, 255 leaves, min_child_samples 100, 140 trees. |
| XGBoost | Wrapper implemented | 50-trial CPU tuning aborted after 3 trials (about 1.5 to 3.5 minutes per trial). Deferred. |
| CatBoost | Wrapper implemented | Not tuned or run yet. |
| TabPFN-3.5 | Wrapper scaffolded | Needs Prior Labs license acceptance and `TABPFN_TOKEN` on headless machines. GPU recommended. |
| TabICLv2 | Wrapper scaffolded | BSD-3-Clause, ungated. GPU recommended. |
| TabDPT 1.3 | Wrapper scaffolded | Apache-2.0. Limited to 128 features, so IEEE-CIS needs feature reduction. |

## Week 1 IEEE-CIS pilot results

All numbers come from the logged run finished Dec 20, 2026 at 16:03 CST on a CPU-only machine (8 cores, 15 GB RAM). Values are the mean over seeds 0 and 1. Logistic regression is deterministic, so its two seeds are identical. LightGBM seed standard deviations are in `results/pilot_ieee_cis/metrics_per_run.csv`.

"In-time" is the past validation month. "Out-of-time" is the future test month. Cost is the asymmetric cost per transaction at the threshold chosen on the validation month (c_FN = 10, c_FP = 1). Review rate is the share flagged at the threshold that flags 5% of validation rows. AURC uses distance from the cost threshold as confidence.

| Model | Test month | Window | ROC-AUC | PR-AUC | Brier | ECE (15, equal-mass) | Cal. slope | Cost | Review rate | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | Mar 2018 | In-time | 0.8435 | 0.4645 | 0.0278 | 0.0103 | 0.838 | 0.2339 | 5.00% | 0.0720 |
| Logistic regression | Mar 2018 | Out-of-time | 0.8352 | 0.4193 | 0.0286 | 0.0116 | 0.737 | 0.2485 | 4.98% | 0.0811 |
| LightGBM | Mar 2018 | In-time | 0.8962 | 0.5848 | 0.0246 | 0.0140 | 1.062 | 0.1909 | 5.00% | 0.0747 |
| LightGBM | Mar 2018 | Out-of-time | 0.8761 | 0.4931 | 0.0269 | 0.0139 | 0.977 | 0.2276 | 4.98% | 0.0863 |
| Logistic regression | Apr 2018 | In-time | 0.8702 | 0.4882 | 0.0271 | 0.0059 | 0.820 | 0.2181 | 5.00% | 0.1036 |
| Logistic regression | Apr 2018 | Out-of-time | 0.8422 | 0.3738 | 0.0258 | 0.0078 | 0.686 | 0.2174 | 4.04% | 0.0998 |
| LightGBM | Apr 2018 | In-time | 0.9249 | 0.6441 | 0.0219 | 0.0080 | 1.118 | 0.1683 | 5.00% | 0.0797 |
| LightGBM | Apr 2018 | Out-of-time | 0.8888 | 0.4601 | 0.0237 | 0.0077 | 0.989 | 0.1963 | 3.85% | 0.0828 |
| Logistic regression | May 2018 | In-time | 0.8690 | 0.4714 | 0.0271 | 0.0059 | 0.866 | 0.2243 | 5.00% | 0.0835 |
| Logistic regression | May 2018 | Out-of-time | 0.8287 | 0.1892 | 0.0389 | 0.0201 | 0.178 | 0.2345 | 6.04% | 0.1502 |
| LightGBM | May 2018 | In-time | 0.9195 | 0.5898 | 0.0237 | 0.0083 | 1.120 | 0.1784 | 5.00% | 0.0920 |
| LightGBM | May 2018 | Out-of-time | 0.8905 | 0.4730 | 0.0240 | 0.0060 | 0.936 | 0.2021 | 6.54% | 0.1550 |

Mean wall-clock time per split run (fit plus validation and test prediction): logistic regression 67.7 s (Mar), 120.4 s (Apr), 183.1 s (May); LightGBM 21.8 s, 28.9 s, 38.2 s.

Paired weekly-block bootstrap on the test month, seed 0, 2,000 replicates, 5 weekly blocks per test month, 95% intervals, difference is logistic regression minus LightGBM:

| Test month | ROC-AUC difference | 95% CI | Brier difference | 95% CI |
|---|---|---|---|---|
| Mar 2018 | -0.0428 | [-0.0544, -0.0321] | 0.0018 | [0.0014, 0.0022] |
| Apr 2018 | -0.0463 | [-0.0560, -0.0407] | 0.0022 | [0.0018, 0.0027] |
| May 2018 | -0.0614 | [-0.0678, -0.0524] | 0.0146 | [0.0040, 0.0321] |

Pilot observations, descriptive only:
- LightGBM ranks better than logistic regression on every test month, and the ROC-AUC gap is larger in May.
- In May 2018, logistic regression degrades sharply: PR-AUC falls from 0.4714 in-time to 0.1892, and the calibration slope falls to 0.178. Several V columns (for example V101, V95, V324) reach values above 800 in May, while their maxima from December to April are at most 66. Linear extrapolation on these shifted features is a plausible cause and will be checked.
- The 5% review-rate threshold transfers closely for March (about 4.98%), drops to about 4% in April for both models, and rises above 6% in May.

Limitations of the pilot: baselines only, two seeds, one dataset, monthly windows rather than the protocol's weekly rolling windows, and the most recent labeled month is reserved for thresholds rather than used for fitting. Numeric features are stored as float32 to fit in 15 GB of RAM.

## Repository layout

```
configs/      dataset configuration: splits, costs, seeds, bootstrap settings
protocol/     pre-registered protocol snapshot
scripts/      download_data.py, feature_audit_ieee_cis.py, run_pilot_ieee_cis.py, bootstrap_from_predictions.py
src/data/     IEEE-CIS loader and leakage-safe temporal splits
src/models/   model wrappers
src/eval/     reliability metrics, decision cost, paired block bootstrap
tests/        pytest suite for metrics and split integrity
results/      summary CSV and JSON files (predictions are gitignored)
docs/         IEEE-CIS feature and leakage audit
```

## Reproduce

```bash
git clone https://github.com/sarveshsathish-tech/tfm-oot-reliability
cd tfm-oot-reliability
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_data.py --dataset ieee_cis
.venv/bin/python scripts/feature_audit_ieee_cis.py
.venv/bin/python scripts/run_pilot_ieee_cis.py --models logreg lightgbm
.venv/bin/python scripts/bootstrap_from_predictions.py --replicates 2000
.venv/bin/python -m pytest -q
```

The download script verifies SHA-256 `22d1ab229422a9e3e9be460baa7b9198f98fbb7ce13271603c505d6a515bb3da`. Allow at least 8 GB of free RAM.

## License and data use

Code license: to be chosen before release. Dataset licenses remain with their providers; IEEE-CIS is non-commercial, including academic research.
