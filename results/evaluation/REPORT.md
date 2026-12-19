# ECRIE evaluation report

_Generated 2026-12-18T20:07:32 by `python ecrie.py evaluate`._

**Data:** 3,535 earnings calls, 474 S&P 500 tickers, 2021-09-13 → 2025-05-15. Positive class (abnormal return > 0): 49.1%.
**Features:** 34 financial, 58 text/sentiment, 768 FinBERT embedding dims.
**Protocol:** 5-fold walk-forward CV by date with an embargo; 3,150 out-of-fold predictions. 95% CIs from 2,000 bootstrap resamples.

## Walk-forward cross-validation

| Config | Learner | Fold-mean AUC | Pooled AUC [95% CI] | p (AUC ≤ 0.5) |
|---|---|---|---|---|
| `text_logreg` | logreg | 0.527 ± 0.020 | 0.528 [0.507, 0.547] | 0.005 |
| `combined_logreg` | logreg | 0.525 ± 0.018 | 0.527 [0.506, 0.548] | 0.007 |
| `financial_logreg` | logreg | 0.519 ± 0.016 | 0.524 [0.503, 0.545] | 0.011 |
| `full_raw768_xgb` | xgb | 0.523 ± 0.017 | 0.524 [0.503, 0.544] | 0.012 |
| `full_pca_xgb` **(selected)** | xgb | 0.525 ± 0.014 | 0.524 [0.503, 0.544] | 0.012 |
| `text_xgb` | xgb | 0.527 ± 0.006 | 0.523 [0.503, 0.543] | 0.017 |
| `full_pca_logreg` | logreg | 0.522 ± 0.016 | 0.521 [0.499, 0.541] | 0.030 |
| `combined_xgb` | xgb | 0.517 ± 0.015 | 0.514 [0.494, 0.535] | 0.081 |
| `financial_xgb` | xgb | 0.502 ± 0.040 | 0.503 [0.482, 0.522] | 0.400 |

Model selection: first config on the pre-declared ladder `full_pca_xgb → full_pca_logreg → combined_logreg → text_logreg` whose pooled AUC ≥ threshold and whose 95% CI excludes 0.5 → **`full_pca_xgb`**.

## Does it beat the financial-only baseline? (paired DeLong, pooled OOF)

Each row compares a config against `financial_logreg`.

| Config | ΔAUC vs baseline | p-value |
|---|---|---|
| `financial_xgb` | -0.022 | 0.032 |
| `text_logreg` | +0.003 | 0.820 |
| `text_xgb` | -0.001 | 0.935 |
| `combined_logreg` | +0.003 | 0.721 |
| `combined_xgb` | -0.010 | 0.434 |
| `full_raw768_xgb` | -0.000 | 0.971 |
| `full_pca_logreg` | -0.004 | 0.650 |
| `full_pca_xgb` | -0.001 | 0.946 |

## Single chronological 70/30 hold-out (the original project's protocol)

Train 2,410 rows (after embargo), test 1,070 rows from 2024-10-31.

| Config | AUC [95% CI] |
|---|---|
| `financial_logreg` | 0.540 [0.505, 0.574] |
| `full_pca_xgb` | 0.545 [0.513, 0.579] |

## Economic check: returns by predicted decile

Top-decile minus bottom-decile mean 3-day abnormal return: **+0.90 pp** (Welch t = 1.72, p = 0.087).

![AUC by config](auc_by_config.png)

![Decile returns](decile_returns.png)
