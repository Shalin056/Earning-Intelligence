# ECRIE evaluation report

_Generated 2026-12-18T21:54:15 by `python ecrie.py evaluate`._

**Data:** 3,535 earnings calls, 474 S&P 500 tickers, 2021-09-13 → 2025-05-15. Positive class (abnormal return > 0): 49.1%.
**Features:** 34 financial, 59 text/sentiment, 768 FinBERT embedding dims.
**Protocol:** 5-fold walk-forward CV by date with an embargo; 3,150 out-of-fold predictions. 95% CIs from 2,000 bootstrap resamples.

## Walk-forward cross-validation

| Config | Learner | Fold-mean AUC | Pooled AUC [95% CI] | p (AUC ≤ 0.5) |
|---|---|---|---|---|
| `text_logreg` | logreg | 0.534 ± 0.018 | 0.534 [0.513, 0.555] | 0.001 |
| `combined_logreg` | logreg | 0.531 ± 0.016 | 0.534 [0.513, 0.554] | 0.001 |
| `full_pca_logreg` **(selected)** | logreg | 0.531 ± 0.012 | 0.533 [0.512, 0.554] | 0.000 |
| `financial_logreg` | logreg | 0.519 ± 0.016 | 0.524 [0.503, 0.545] | 0.011 |
| `full_raw768_xgb` | xgb | 0.527 ± 0.021 | 0.523 [0.502, 0.545] | 0.016 |
| `text_xgb` | xgb | 0.524 ± 0.012 | 0.521 [0.501, 0.543] | 0.020 |
| `full_pca_xgb` | xgb | 0.518 ± 0.025 | 0.516 [0.496, 0.537] | 0.070 |
| `combined_xgb` | xgb | 0.517 ± 0.019 | 0.516 [0.495, 0.537] | 0.070 |
| `financial_xgb` | xgb | 0.502 ± 0.040 | 0.503 [0.482, 0.522] | 0.400 |

Model selection: first config on the pre-declared ladder `full_pca_xgb → full_pca_logreg → combined_logreg → text_logreg` whose pooled AUC ≥ threshold and whose 95% CI excludes 0.5 → **`full_pca_logreg`**.

## Does it beat the financial-only baseline? (paired DeLong, pooled OOF)

Each row compares a config against `financial_logreg`.

| Config | ΔAUC vs baseline | p-value |
|---|---|---|
| `financial_xgb` | -0.022 | 0.032 |
| `text_logreg` | +0.010 | 0.484 |
| `text_xgb` | -0.003 | 0.841 |
| `combined_logreg` | +0.009 | 0.247 |
| `combined_xgb` | -0.009 | 0.524 |
| `full_raw768_xgb` | -0.001 | 0.936 |
| `full_pca_logreg` | +0.009 | 0.285 |
| `full_pca_xgb` | -0.008 | 0.531 |

## Single chronological 70/30 hold-out (the original project's protocol)

Train 2,410 rows (after embargo), test 1,070 rows from 2024-10-31.

| Config | AUC [95% CI] |
|---|---|
| `financial_logreg` | 0.540 [0.505, 0.574] |
| `full_pca_logreg` | 0.540 [0.504, 0.577] |

## Economic check: returns by predicted decile

Top-decile minus bottom-decile mean 3-day abnormal return: **+1.47 pp** (Welch t = 2.87, p = 0.004).

![AUC by config](auc_by_config.png)

![Decile returns](decile_returns.png)
