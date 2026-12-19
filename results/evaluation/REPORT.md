# ECRIE evaluation report

_Generated 2026-12-18T18:27:02 by `python ecrie.py evaluate`._

**Data:** 3,535 earnings calls, 474 S&P 500 tickers, 2021-09-13 → 2025-05-15. Positive class (abnormal return > 0): 49.1%.
**Features:** 34 financial, 55 text/sentiment, 768 FinBERT embedding dims.
**Protocol:** 5-fold walk-forward CV by date with an embargo; 3,150 out-of-fold predictions. 95% CIs from 2,000 bootstrap resamples.

## Walk-forward cross-validation

| Config | Learner | Fold-mean AUC | Pooled AUC [95% CI] | p (AUC ≤ 0.5) |
|---|---|---|---|---|
| `combined_logreg` | logreg | 0.528 ± 0.014 | 0.533 [0.513, 0.555] | 0.000 |
| `full_pca_logreg` **(selected)** | logreg | 0.526 ± 0.019 | 0.530 [0.510, 0.551] | 0.002 |
| `text_logreg` | logreg | 0.522 ± 0.012 | 0.526 [0.506, 0.546] | 0.005 |
| `financial_logreg` | logreg | 0.519 ± 0.016 | 0.524 [0.503, 0.545] | 0.011 |
| `text_xgb` | xgb | 0.521 ± 0.016 | 0.519 [0.500, 0.539] | 0.028 |
| `full_pca_xgb` | xgb | 0.514 ± 0.032 | 0.515 [0.494, 0.535] | 0.069 |
| `combined_xgb` | xgb | 0.513 ± 0.024 | 0.514 [0.494, 0.535] | 0.084 |
| `full_raw768_xgb` | xgb | 0.512 ± 0.026 | 0.512 [0.491, 0.532] | 0.133 |
| `financial_xgb` | xgb | 0.502 ± 0.040 | 0.503 [0.482, 0.522] | 0.400 |

Model selection: first config on the pre-declared ladder `full_pca_xgb → full_pca_logreg → combined_logreg → text_logreg` whose pooled AUC ≥ threshold and whose 95% CI excludes 0.5 → **`full_pca_logreg`**.

## Does it beat the financial-only baseline? (paired DeLong, pooled OOF)

Each row compares a config against `financial_logreg`.

| Config | ΔAUC vs baseline | p-value |
|---|---|---|
| `financial_xgb` | -0.022 | 0.032 |
| `text_logreg` | +0.001 | 0.924 |
| `text_xgb` | -0.005 | 0.722 |
| `combined_logreg` | +0.009 | 0.197 |
| `combined_xgb` | -0.010 | 0.419 |
| `full_raw768_xgb` | -0.013 | 0.330 |
| `full_pca_logreg` | +0.006 | 0.447 |
| `full_pca_xgb` | -0.010 | 0.450 |

## Single chronological 70/30 hold-out (the original project's protocol)

Train 2,410 rows (after embargo), test 1,070 rows from 2024-10-31.

| Config | AUC [95% CI] |
|---|---|
| `full_pca_logreg` | 0.554 [0.519, 0.588] |
| `financial_logreg` | 0.540 [0.505, 0.574] |

## Economic check: returns by predicted decile

Top-decile minus bottom-decile mean 3-day abnormal return: **+1.11 pp** (Welch t = 2.12, p = 0.034).

![AUC by config](auc_by_config.png)

![Decile returns](decile_returns.png)
