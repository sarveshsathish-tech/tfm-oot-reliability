# Pre-registered protocol (snapshot of the approved blueprint, Dec 20, 2026)

Source: "TFM Out-of-Time Reliability: Research Blueprint and Pre-Registered Protocol" Page.
This file is a text snapshot for version control. Freeze with a git tag before the full Week 1 TFM runs.

## Hypotheses
- H1 (primary, ranking): On forward-in-time windows, the best TFM is not worse than the best tuned GBDT in ROC-AUC and PR-AUC by more than a non-inferiority margin of 0.005 ROC-AUC.
- H2 (primary, calibration drift): The out-of-time minus in-time degradation in calibration (Brier, adaptive-bin ECE, absolute calibration slope deviation from 1) is larger for TFMs than for tuned GBDTs, aggregated across datasets.
- H3 (secondary, threshold transfer): A threshold chosen on the past window yields a larger realized cost overrun or review-rate deviation on the future window for TFMs than for GBDTs.
- H4 (secondary, selective decisions): TFM risk-coverage curves (AURC) degrade more from in-time to out-of-time than GBDT curves.
- H5 (secondary, mitigation): Rolling recalibration on the most recent labeled window removes at least half of any TFM calibration gap.

## Datasets
Core suite: IEEE-CIS Fraud, Lending Club, Home Credit stability, BAF Base. Amex non-IID excluded (customer-grouped, not temporal).

## Models
TFMs: TabPFN-3.5 (primary), TabICLv2, TabDPT 1.3. Baselines: LightGBM, XGBoost, CatBoost (tuned), regularized logistic regression.
- Primary TFM context: most recent 50,000 labeled rows before the prediction window, same rows for every TFM.
- Matched-context control: GBDTs trained on exactly the TFM context rows.
- Full-history baselines: GBDTs and logistic regression on all available past labeled rows.
- HPO: 50 random-search trials per GBDT per dataset, tuned once on the first rolling origin with a forward validation window inside past data, then refit per window. Logistic regression: 10 regularization strengths on the same window.
- TFMs: default inference settings and ensemble sizes.
- Preprocessing fit on past data only.

## Metrics
- Ranking: ROC-AUC, PR-AUC per future window.
- Calibration: Brier, log-loss (clip [1e-6, 1-1e-6]), adaptive equal-mass ECE with 15 bins, calibration slope and intercept from logistic recalibration on the evaluation window.
- Threshold transfer: thresholds chosen on the most recent labeled past window, applied unchanged to the future window.
- Cost(t) = (c_FP * FP(t) + c_FN * FN(t)) / N. Fraud: c_FN = 10, c_FP = 1. Credit: c_FN = 5, c_FP = 1. Second operating point: past-window review rate 5% (fraud) or 10% (credit).
- Selective decisions: risk-coverage with confidence = |p - decision threshold|, summarized by AURC.
- Rolling windows: IEEE-CIS weekly, Home Credit and BAF monthly, Lending Club quarterly.
- Repetition: 5 seeds (Week 1: 2 seeds). Mean and SD across seeds.
- Inference: paired block bootstrap over time blocks, 2,000 replicates, 95% intervals. Holm correction across the four core datasets.

## Ablations
A1 context size (2k, 10k, 50k, 100k, all); A2 context recency; A3 rolling recalibration (none, Platt, isotonic, temperature); A4 label delay (0, 1, 2 windows); A5 training window length; A6 class imbalance; A7 feature width (top-128), if time.
