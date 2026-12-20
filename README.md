# Out-of-Time Reliability of Tabular Foundation Models for Fraud and Credit Risk

**Do new AI models for spreadsheet data keep giving honest risk probabilities when the real world shifts from month to month?**

> **Project status:** Week 1 pilot complete on IEEE-CIS Fraud (590,540 transactions) with CPU baselines (Logistic Regression and tuned LightGBM) and 22 passing leakage/metric tests. Tabular foundation models (TabPFN-3.5, TabICLv2, TabDPT) are scaffolded and queued for GPU runs next. No TFM results are claimed yet.

---

## Plain-English Overview

Banks, payment networks, and lenders run machine learning models on structured tables (transactions, credit histories, account activity) to answer questions like:

- *"What is the probability this card payment is fraud?"*
- *"What is the probability this borrower will default?"*

Those probability scores drive automated, real-money cutoffs: approve automatically, decline automatically, or route to a human analyst.

Recently, a new class of AI models built specifically for tabular data, called **tabular foundation models (TFMs)** such as **TabPFN** and **TabICL**, have started matching or beating the traditional industry workhorses (gradient-boosted trees like LightGBM and XGBoost) with very little manual tuning.

**The problem:** Almost all existing benchmarks evaluate these models on static snapshots and only measure *ranking* (whether risky cases score higher than safe ones). In real fraud and lending systems, ranking is not enough:
1. **Probabilities must stay honest (calibrated):** If a model says a batch of transactions has a 10% chance of fraud, roughly 10% should actually be fraud.
2. **Cutoffs must survive time:** Fraud tactics and economic conditions change every month. A model can keep a strong headline ranking score while its probability scale quietly drifts, causing yesterday's approval/review thresholds to flood analysts with false alarms or miss real fraud.

```mermaid
flowchart LR
    P["Past Months<br/>(Historical Fraud & Loans)"] --> T["Train Model &<br/>Freeze Dollar/Review Cutoffs"]
    T --> G["Time Passes<br/>(Fraud Patterns & Economy Shift)"]
    G --> F["Future Month<br/>(Unseen Real Transactions)"]
    F --> Q{"Do probabilities &<br/>frozen cutoffs still hold up?"}
    Q --> R1["1. Ranking (ROC-AUC, PR-AUC)"]
    Q --> R2["2. Probability Honesty (Brier, ECE, Slope)"]
    Q --> R3["3. Real-World Cost & Review Rate Drift"]
```

**Research question:** When trained on past months and tested on future months of real fraud and credit data, do tabular foundation models keep calibrated probabilities, stable decision cutoffs, and reliable uncertainty estimates compared with tuned gradient boosting and logistic regression?

The full pre-registered hypotheses, statistical plan, and ablations live in [protocol/PROTOCOL.md](protocol/PROTOCOL.md).

---

## What We Measure (and Why It Matters)

| Metric | Plain-English Meaning | Why Risk Teams Care |
|---|---|---|
| **ROC-AUC / PR-AUC** | How well the model ranks risky cases above safe ones | Standard headline accuracy, especially PR-AUC when fraud is rare (1% to 4%) |
| **Brier Score & ECE** | How close predicted probabilities are to true outcomes | Measures whether "10% predicted risk" actually means 10% real risk |
| **Calibration Slope** | Whether predicted risk is overconfident (`< 1`) or underconfident (`> 1`) | Ideal is `1.0`; a sharp drop signals probability breakdown under shift |
| **Frozen-Threshold Cost** | Realized dollar/error cost (`c_FN = 10`, `c_FP = 1`) using a cutoff picked on past data | Tests whether automated approve/decline rules keep working without retuning |
| **Realized Review Rate** | Share of future transactions flagged by a cutoff calibrated to flag 5% in the past | Checks whether human review queues suddenly starve or overflow next month |
| **AURC (Selective Risk)** | Error rate as the model abstains on its most uncertain predictions | Tests whether the model "knows when it doesn't know" |

---

## Early Takeaway from the Week 1 Pilot (IEEE-CIS Fraud)

Before running foundation models on GPUs, we built the full leakage-audited benchmark and ran baselines on **590,540 real IEEE-CIS fraud transactions** across three future test months (March, April, May 2018):

- **Even strong tree models see cutoff drift:** Tuned LightGBM stays well-ranked (`0.876` to `0.891` ROC-AUC) and well-calibrated (`0.936` to `0.989` slope), yet a frozen 5% validation review cutoff drifts down to **3.85%** in April and up to **6.54%** in May.
- **Linear models break under feature shift:** In May 2018, several transaction features (`V101`, `V95`, `V324`) spike above 800 when their prior maximum was 66. Logistic regression's PR-AUC drops from `0.471` (in-time) to `0.189` (out-of-time), and its calibration slope collapses to `0.178`.
- **Why this matters for Week 2:** This gives us a clean, real-world stress test to see whether TabPFN-3.5, TabICLv2, and TabDPT stay calibrated like LightGBM or break under temporal covariate shift.

---

## Evaluation Design

### 1. Chronological forward splits (IEEE-CIS pilot)

Every split mimics real deployment: models train on earlier months, pick decision thresholds on the most recent labeled month before a one-month operational gap, and are evaluated untouched on a future test month.

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    axisFormat  %b %Y
    title IEEE-CIS Forward Splits (Pilot)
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

Our date-based splits match the stored BeyondArena split indices exactly for all three splits.

### 2. Leakage-free technical pipeline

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

**Leakage controls (verified by automated tests in `tests/`):**
- All preprocessing statistics (medians, scalers, one-hot vocabularies, category maps) are fit on past training rows only; corrupting every future row leaves them byte-for-byte unchanged.
- Unseen future categories map cleanly to missing.
- Identifier and time columns (`TransactionID`, `Transaction_date`, `day`, and client identifier `uid`) are excluded from model inputs.
- Hyperparameters are tuned once on the earliest origin and never touched on test months.

---

## Dataset Suite & Model Roadmap

### Datasets

| Dataset | Source | Rows | Model Inputs | Time Range | Positive Rate | Phase |
|---|---|---|---|---|---|---|
| **IEEE-CIS Fraud** | TabArena/BeyondArena `ieee_fraud_detection` | 590,540 | 431 (382 numeric, 49 categorical) | 2017-12 to 2018-05 | 3.50% | Week 1 pilot (done) |
| **Lending Club** | BeyondArena `lending_club` | 1,064,751 | 95 (before text drops) | 2008-04 to 2016-12 | 19.56% | Week 2 |
| **Home Credit Stability** | BeyondArena `home_credit_default_stability` | 1,224,927 | 710 | 2019-01 to 2020-10 | 3.10% | Week 2 |
| **Bank Account Fraud (Base)** | Kaggle BAF suite | 1,000,000 | 30 | Month 0 to 7 | 1.10% | Week 2 |

IEEE-CIS monthly fraud rates: 2.585% (Dec 2017), 4.002% (Jan), 4.007% (Feb), 3.954% (Mar), 3.381% (Apr), 3.486% (May 2018). Full feature and shift audit: [docs/ieee_cis_feature_audit.md](docs/ieee_cis_feature_audit.md). Raw datasets are downloaded via script and never committed.

### Models

| Model | Category | Status | Notes |
|---|---|---|---|
| **Logistic Regression** | Linear baseline | Run in pilot | L2 regularized (`C = 0.1` tuned on log-loss), standardized numerics + missing indicators + one-hot categoricals |
| **LightGBM** | GBDT baseline | Run in pilot | 50 random-search trials on validation ROC-AUC with early stopping (`lr=0.03`, 255 leaves, 140 trees) |
| **XGBoost / CatBoost** | GBDT baselines | Wrappers ready | Deferred to GPU run (50-trial CPU XGBoost took ~2.5 min/trial) |
| **TabPFN-3.5** | Tabular FM | Wrapper scaffolded | Requires Prior Labs license acceptance (`TABPFN_TOKEN`) + 24 GB GPU |
| **TabICLv2** | Tabular FM | Wrapper scaffolded | BSD-3-Clause, ungated; 24 GB GPU |
| **TabDPT 1.3** | Tabular FM | Wrapper scaffolded | Apache-2.0, ungated; max 128 features (paired with top-128 feature ablation) |

---

## Week 1 IEEE-CIS Pilot Results

All numbers come from the logged run finished Dec 20, 2026 at 16:03 CST on an 8-core CPU machine (15 GB RAM), averaged over seeds 0 and 1. Logistic regression is deterministic across seeds; per-seed LightGBM results are in `results/pilot_ieee_cis/metrics_per_run.csv`.

| Model | Test Month | Window | ROC-AUC | PR-AUC | Brier | ECE (15-bin) | Cal. Slope | Cost | Review Rate | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | Mar 2018 | In-time | 0.8435 | 0.4645 | 0.0278 | 0.0103 | 0.838 | 0.2339 | 5.00% | 0.0720 |
| Logistic Regression | Mar 2018 | Out-of-time | 0.8352 | 0.4193 | 0.0286 | 0.0116 | 0.737 | 0.2485 | 4.98% | 0.0811 |
| LightGBM | Mar 2018 | In-time | 0.8962 | 0.5848 | 0.0246 | 0.0140 | 1.062 | 0.1909 | 5.00% | 0.0747 |
| LightGBM | Mar 2018 | Out-of-time | 0.8761 | 0.4931 | 0.0269 | 0.0139 | 0.977 | 0.2276 | 4.98% | 0.0863 |
| Logistic Regression | Apr 2018 | In-time | 0.8702 | 0.4882 | 0.0271 | 0.0059 | 0.820 | 0.2181 | 5.00% | 0.1036 |
| Logistic Regression | Apr 2018 | Out-of-time | 0.8422 | 0.3738 | 0.0258 | 0.0078 | 0.686 | 0.2174 | 4.04% | 0.0998 |
| LightGBM | Apr 2018 | In-time | 0.9249 | 0.6441 | 0.0219 | 0.0080 | 1.118 | 0.1683 | 5.00% | 0.0797 |
| LightGBM | Apr 2018 | Out-of-time | 0.8888 | 0.4601 | 0.0237 | 0.0077 | 0.989 | 0.1963 | 3.85% | 0.0828 |
| Logistic Regression | May 2018 | In-time | 0.8690 | 0.4714 | 0.0271 | 0.0059 | 0.866 | 0.2243 | 5.00% | 0.0835 |
| Logistic Regression | May 2018 | Out-of-time | 0.8287 | 0.1892 | 0.0389 | 0.0201 | 0.178 | 0.2345 | 6.04% | 0.1502 |
| LightGBM | May 2018 | In-time | 0.9195 | 0.5898 | 0.0237 | 0.0083 | 1.120 | 0.1784 | 5.00% | 0.0920 |
| LightGBM | May 2018 | Out-of-time | 0.8905 | 0.4730 | 0.0240 | 0.0060 | 0.936 | 0.2021 | 6.54% | 0.1550 |

**Paired weekly-block bootstrap** (test month, seed 0, 2,000 replicates, 95% CI, Logistic Regression minus LightGBM):

| Test Month | ROC-AUC Diff | 95% CI | Brier Diff | 95% CI |
|---|---|---|---|---|
| Mar 2018 | -0.0428 | [-0.0544, -0.0321] | +0.0018 | [0.0014, 0.0022] |
| Apr 2018 | -0.0463 | [-0.0560, -0.0407] | +0.0022 | [0.0018, 0.0027] |
| May 2018 | -0.0614 | [-0.0678, -0.0524] | +0.0146 | [0.0040, 0.0321] |

Mean wall-clock time per split run (fit + validation + test): Logistic Regression 67.7 s / 120.4 s / 183.1 s; LightGBM 21.8 s / 28.9 s / 38.2 s.

*Pilot limitations:* CPU baselines only, two seeds, one dataset, monthly windows rather than weekly rolling windows, and float32 numeric storage to fit in 15 GB RAM.

---

## Repository Structure

```text
configs/      dataset configs (splits, costs, seeds, bootstrap parameters)
protocol/     pre-registered research protocol snapshot
scripts/      download_data.py, feature_audit_ieee_cis.py, run_pilot_ieee_cis.py, bootstrap_from_predictions.py
src/data/     IEEE-CIS loader and chronological split builders
src/models/   unified wrappers for baselines and tabular foundation models
src/eval/     reliability metrics, asymmetric cost, risk-coverage, paired block bootstrap
tests/        22 pytest tests verifying metric accuracy and zero temporal leakage
results/      summary CSV and JSON files (raw predictions are gitignored)
docs/         IEEE-CIS feature and temporal drift audit
```

---

## Reproduce the Pilot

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

`download_data.py` verifies SHA-256 `22d1ab229422a9e3e9be460baa7b9198f98fbb7ce13271603c505d6a515bb3da`. Allow at least 8 GB of free RAM.

---

## License and Data Use

Code license: to be selected before full paper release. Dataset licenses remain with their original providers (IEEE-CIS is restricted to non-commercial and academic research use).
