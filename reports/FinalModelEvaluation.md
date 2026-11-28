# Model Evaluation Report

This project has two versions of its modeling pipeline. **v1** (the original) reported a PR-AUC of 0.80, but that number is **not reliable**: it came from label leakage and a random train/test split. **v2** fixes both and evaluates the model in two ways. Every version is logged as its own MLflow run in the `FraudDetection` experiment, so all results can be compared side by side.

## Contents

1. [Summary](#1-summary)
2. [Evaluation setup (v2)](#2-evaluation-setup-v2)
3. [v2: monthly retraining (walk-forward)](#3-v2-monthly-retraining-walk-forward), the headline result
4. [v2: model trained once (static)](#4-v2-model-trained-once-static)
5. [v1: original pipeline (superseded)](#5-v1-original-pipeline-superseded)
6. [Methodology notes and next steps](#6-methodology-notes-and-next-steps)

---

## 1. Summary

| Version | How the model is evaluated | Test PR-AUC | Precision | Recall | Reliable? |
|---------|----------------------------|-------------|-----------|--------|-----------|
| v1 | Random split, features with label leakage, threshold 0.5 | 0.800 | 0.263 | 0.854 | ❌ No (leakage + random split) |
| v2 static | Trained once on data up to Dec 2017, scores the next ~2 years | 0.018 | 0.126 | 0.016 | ✅ Yes, but it measures a model that is never updated |
| **v2 walk-forward** | **Retrained monthly, 30-day label delay, thresholds chosen on past months** | **0.886** | **0.280** | **0.932** | ✅ **Yes: this is how the model would run in production** |

All v2 numbers are on the same test period (2017-12-04 → 2019-10-31: 1,691,468 transactions, 3,031 frauds, 0.18%). A random model would get a PR-AUC equal to the fraud rate, about 0.002.

**Key findings**
- **Fraud in this dataset changes pattern at the end of 2017.** From 2010 to 2016, about 85% of frauds are online transactions. From late 2017, 97% are in-person transactions in a single city (Rome). A model trained once before that change misses almost all later fraud (static PR-AUC 0.018).
- **Monthly retraining recovers within 2–3 months.** Once a few weeks of labeled Rome-era fraud are available, XGBoost detects the new pattern well: PR-AUC is ≥ 0.81 in every month from March 2018 on, and 0.886 over the whole test period.
- **v1's 0.80 hid both problems.** Its random split put Rome-era frauds into training, and its aggregate features were computed from the labels.
- **Caveat:** the new pattern is very easy to learn once seen (86% of Rome transactions in the test period are fraud). The high walk-forward score says more about this synthetic dataset than about real-world fraud.

---

## 2. Evaluation setup (v2)

| Item | v2 choice |
|------|-----------|
| Features | Client/card aggregates (`trans_count_cli`, `avg_amount_cli`, `max_amount_cli`, `trans_count_card`) computed **point-in-time** from each client's/card's earlier transactions only, without labels |
| Train/test split | **Time-based**: train = earliest 80% of the timeline (2010-01-01 → 2017-12-04), test = most recent 20% (2017-12-04 → 2019-10-31) |
| Tuning | Optuna, 15 trials, time-ordered 3-fold CV (`TimeSeriesSplit`) on the most recent half of the training period. Folds whose validation window has no frauds are skipped (this run: fold 1, around 2014) |
| Model | XGBoost (native categorical support, `hist` tree method) |
| Decision threshold | Goal: **maximize recall with precision ≥ 0.5**, chosen on data **before** the period being scored, never on the test set |

---

## 3. v2: monthly retraining (walk-forward)

MLflow run: `19b92b10c0ef429eb262d78ef26ce7f0` (`v2_walk_forward_monthly_retraining`) · Script: `src/walk_forward.py` · Runtime: 45 min

This simulates production: every month, the model is retrained on recent data and used to score the following month.

**Setup** (fixed before looking at any results)
- **Retraining:** the model for month *m* is trained on the **24 most recent months** of labeled data, ending **30 days before *m* starts**. This simulates the delay before fraud labels (chargebacks) become available.
- **Threshold:** chosen with the goal above on the latest earlier month whose labels are already available. For December 2017 that's December 2016, because January to October 2017 contain no frauds.
- **Hyperparameters:** the same as the static model (tuned on pre-test data only).

### Results (all 23 test months pooled)

| Metric | Value |
|--------|-------|
| PR-AUC | **0.886** |
| ROC-AUC | 0.994 |
| Precision at monthly thresholds | 0.280 |
| Recall at monthly thresholds | 0.932 |
| Flagged transactions | 10,086 (TP 2,825 · FP 7,261 · FN 206) |

![Walk-forward results: pooled PR curve and PR-AUC by month](figures/v2_walk_forward.png)

*This figure was generated before the logistic regression baseline was dropped, so it still shows the baseline (orange, near zero). See [section 6](#6-methodology-notes-and-next-steps).*

### Month by month

| Period | What happens | PR-AUC |
|--------|--------------|--------|
| Dec 2017 | Model trained up to 2017-11-04, before the first Rome fraud (2017-11-19) | 0.005 |
| Jan 2018 | First retrain that includes Rome frauds (only 35 of them, from November) | 0.128 |
| Feb 2018 | December's Rome frauds added | 0.651 |
| Mar 2018 → Oct 2019 | Model has adapted | 0.81 – 1.00 (all 20 months ≥ 0.81) |

### Interpretation

- **Retraining solves the static model's failure, with a 2–3 month blind spot.** After the fraud pattern changes, most new fraud is missed until enough labeled examples arrive. In production, drift monitoring should catch that window, for example with an alert when the share of flagged transactions or the confirmed fraud rate jumps.
- **Why precision (0.28) is below the 0.5 goal.** The thresholds for January–March 2018 were chosen on months where the model hadn't adapted yet. That produced very low thresholds (around 0.01–0.02) that flagged 6,870 transactions in those three months, vs. 3,216 in the other 20 test periods combined. As a secondary figure, *computed after seeing the results*: from March 2018 on, pooled precision is 0.54 and recall 0.97, which meets the goal.
- **The score partly reflects how easy the new pattern is.** In the test period, 86% of Rome transactions are fraud, so once the model has seen it, it's close to a one-feature rule. Don't read 0.886 as "this model would get 0.89 on real data".

### Served model

The app serves the **last model of this evaluation**: the one that scores October 2019, the final month of the dataset. `src/export_model.py` rebuilds it with the same rules and writes `app/serving_model.pkl` and `app/serving_config.json`:

| Item | Value |
|------|-------|
| Training window | 2017-09-01 → 2019-09-01 (24 months, 30-day label delay) |
| Decision threshold | 0.156, chosen on August 2019 out-of-time predictions |
| October 2019 (not seen in training) | PR-AUC 0.998 · precision 0.99 · recall 1.00 (175 of 175 frauds, 2 false alarms) |

The rebuild matches the walk-forward run exactly (same threshold and same October PR-AUC). The dataset ends in October 2019, so in a real deployment this model would be retrained monthly in the same way.

---

## 4. v2: model trained once (static)

MLflow run: `c8b5af0eed0d42cfbf074dacdde63797` (`v2_time_split_no_leakage`) · Script: `src/pipeline.py` · Runtime: 34 min

This answers: *"If the model is trained once and never updated, does it keep working for two years?"*

### Periods

| Set | Dates | Transactions | Frauds |
|-----|-------|--------------|--------|
| Fit (model training) | 2010-01-01 → ~2016-10 | 5,750,989 | ~9,340 |
| Validation (threshold selection) | ~2016-10 → 2017-12-04 | 1,014,880 | ~440 |
| Test | 2017-12-04 → 2019-10-31 | 1,691,468 | 3,031 |

### Results

| Set | PR-AUC | Threshold | Precision | Recall |
|-----|--------|-----------|-----------|--------|
| Tuning CV (2 usable folds) | 0.665 | – | – | – |
| Validation (period just before test) | 0.557 | 0.602 | 0.509 | 0.546 (goal met) |
| **Test** | **0.018** | 0.602 | 0.126 | 0.016 |

On test: ROC-AUC 0.770; 372 transactions flagged (TP 47 · FP 325 · FN 2,984).

![Static model: PR curve on the test set](figures/v2_static_pr_curve.png)

*This figure was generated before the logistic regression baseline was dropped, so it still shows the baseline's curve (orange, near zero).*

### Why it fails: the fraud pattern changes (concept drift)

- **Fraud moves from online to in-person in one city.** From 2010 to 2016, about 85% of frauds are online transactions. In the test period, **97% of frauds (2,936 of 3,031) are in-person transactions with `merchant_city = Rome`**, and 86% of all Rome transactions there are fraudulent.
- **The model never saw this pattern.** The first Rome fraud appears on 2017-11-19, two weeks before the test cutoff. Those 43 frauds fall in the validation slice, so the fit data contains none.
- **The model relies on "what and where".** `merchant_category`, `use_chip` and `merchant_city` account for about 85% of XGBoost's total gain. It learned the online-fraud signature well (in-sample PR-AUC 0.84), but that signature barely appears after 2017. Test PR-AUC is about 0.004–0.008 in every quarter except 2018 Q4 (0.11), the only stretch with some online fraud (9%).
- **This was ruled out:** features that grow over time (`trans_count_cli`, `trans_count_card`, `days_since_acct_open`) stay within the training range for more than 99% of test rows.

**Takeaway:** a fraud model can't be trained once and left alone. This result is the motivation for the walk-forward evaluation in section 3.

---

## 5. v1: original pipeline (superseded)

> ⚠️ **These numbers are not reliable.** In v1, the client/card aggregates were computed from the labels over the full dataset (label leakage), the train/test split was random rather than time-based, tuning used shuffled CV, and metrics were reported only at the default 0.5 threshold. See [Project Versions](../README.md#project-versions) in the README.

MLflow run: `848720529722480596b667cae3a185a0`

| Metric | Value |
|--------|-------|
| PR-AUC | 0.7998 |
| ROC-AUC | 0.9900 |

### Classification report (threshold 0.5)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Non-fraud (0) | 0.9998 | 0.9964 | 0.9981 | 1,688,906 |
| Fraud (1) | 0.2630 | 0.8540 | 0.4021 | 2,562 |
| Macro avg | 0.6314 | 0.9252 | 0.7001 | 1,691,468 |
| Weighted avg | 0.9987 | 0.9962 | 0.9972 | 1,691,468 |

### Original analysis (as written for v1)

The model was evaluated on a test set of **1,691,468 transactions**, of which **2,562 were fraudulent** (~0.15% fraud rate). The **PR-AUC of ~0.8** is the more meaningful metric, and represents a decent result considering the extreme class imbalance and limited tuning:
- **Recall of 0.854** on the fraud class means the model detects 85.4% of all fraudulent transactions in the test set.
- **Precision of 0.263** on the fraud class means only 1 in 4 flagged transactions is actually fraudulent.
- **ROC-AUC of 0.99** is misleading in this context due to class imbalance; precision, recall and PR-AUC are the meaningful indicators.

At production scale, a recall of 85.4% still leaves a meaningful number of fraudulent transactions undetected, while a precision of 26.3% generates significant friction for legitimate customers. Several avenues exist to improve this, including threshold tuning, cost-sensitive learning and richer feature engineering. Defining the right targets is ultimately a business decision that requires alignment with fraud experts, risk managers and stakeholders.

**Retrospective:** the v2 review found that this evaluation was itself flawed (leakage + random split), so the figures above overstate real-world performance. v2 replaces them.

---

## 6. Methodology notes and next steps

**Notes**
- **Logistic regression baseline (dropped).** v2 first included a logistic regression baseline evaluated the same way. It stayed close to random in every setup (test PR-AUC 0.003 static, 0.009 walk-forward). With linear terms and one-hot encoding capped at 30 categories, it can't isolate the category, city and channel combinations that define fraud here, so it was removed from the code. Its metrics remain in the two v2 MLflow runs.
- **Skipped tuning fold.** In the time-ordered CV, the first fold (around 2014) had no validation frauds. PR-AUC is undefined there, so it was skipped and tuning used 2 of the 3 folds.
- **Number of trees.** Tuning uses up to 200 trees with early stopping, but `train.py` doesn't pass `n_estimators`, so final models use XGBoost's default of 100. This was also the case in v1.

**Possible next steps**
- Make features less tied to specific places, such as distance from the client's home or whether a city is new for that client, so the model is less dependent on retraining to catch a new location.
- Add drift monitoring (share of flagged transactions, fraud rate among confirmed cases) to shorten the 2–3 month blind spot.
- Pass the early-stopped number of trees from tuning to training.
- Re-tune hyperparameters periodically inside the walk-forward loop instead of reusing the pre-test tuning.
