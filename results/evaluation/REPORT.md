# ECRIE evaluation report

_Generated 2026-12-19T15:14:12 by `python ecrie.py evaluate`._

**Data:** 3,535 earnings calls, 474 S&P 500 tickers, 2021-09-13 → 2025-05-15. Positive class (abnormal return > 0): 49.1%.
**Features:** 34 financial, 59 text/sentiment, 768 FinBERT embedding dims.
**Protocol:** 5-fold walk-forward CV by date with an embargo; 3,150 out-of-fold predictions. 95% CIs from 2,000 bootstrap resamples.

## Walk-forward cross-validation

| Config | Learner | Fold-mean AUC | Pooled AUC [95% CI] | p (AUC ≤ 0.5) |
|---|---|---|---|---|
| `full_pca_logreg` **(selected)** | logreg | 0.533 ± 0.017 | 0.539 [0.517, 0.559] | 0.000 |
| `text_logreg` | logreg | 0.537 ± 0.013 | 0.538 [0.518, 0.558] | 0.001 |
| `combined_logreg` | logreg | 0.534 ± 0.018 | 0.538 [0.517, 0.558] | 0.000 |
| `text_xgb` | xgb | 0.529 ± 0.015 | 0.525 [0.504, 0.546] | 0.008 |
| `full_raw768_xgb` | xgb | 0.525 ± 0.019 | 0.523 [0.502, 0.544] | 0.019 |
| `financial_logreg` | logreg | 0.515 ± 0.019 | 0.520 [0.500, 0.540] | 0.025 |
| `combined_xgb` | xgb | 0.518 ± 0.025 | 0.516 [0.496, 0.537] | 0.055 |
| `full_pca_xgb` | xgb | 0.516 ± 0.021 | 0.515 [0.494, 0.536] | 0.089 |
| `financial_xgb` | xgb | 0.494 ± 0.033 | 0.499 [0.479, 0.519] | 0.514 |

Model selection: first config on the pre-declared ladder `full_pca_xgb → full_pca_logreg → combined_logreg → text_logreg` whose pooled AUC ≥ threshold and whose 95% CI excludes 0.5 → **`full_pca_logreg`**.

## Does it beat the financial-only baseline? (paired DeLong, pooled OOF)

Each row compares a config against `financial_logreg`.

| Config | ΔAUC vs baseline | p-value |
|---|---|---|
| `financial_xgb` | -0.021 | 0.053 |
| `text_logreg` | +0.018 | 0.200 |
| `text_xgb` | +0.005 | 0.734 |
| `combined_logreg` | +0.018 | 0.046 |
| `combined_xgb` | -0.004 | 0.776 |
| `full_raw768_xgb` | +0.003 | 0.829 |
| `full_pca_logreg` | +0.018 | 0.048 |
| `full_pca_xgb` | -0.006 | 0.674 |

## Single chronological 70/30 hold-out (the original project's protocol)

Train 2,410 rows (after embargo), test 1,070 rows from 2024-10-31.

| Config | AUC [95% CI] |
|---|---|
| `full_pca_logreg` | 0.546 [0.511, 0.583] |
| `financial_logreg` | 0.537 [0.503, 0.572] |

## Economic check: returns by predicted decile

Top-decile minus bottom-decile mean 3-day abnormal return: **+1.73 pp** (Welch t = 3.40, p = 0.001).

![AUC by config](auc_by_config.png)

![Decile returns](decile_returns.png)
