# ECRIE evaluation report

_Generated 2026-12-20T15:54:50 by `python ecrie.py evaluate`._

**Data:** 6,156 earnings calls, 474 S&P 500 tickers, 2021-05-18 → 2025-05-15. Positive class (abnormal return > 0): 50.7%.
**Features:** 34 financial, 59 text/sentiment, 768 FinBERT embedding dims.
**Protocol:** 5-fold walk-forward CV by date with an embargo; 5,559 out-of-fold predictions. 95% CIs from 2,000 bootstrap resamples.

## Walk-forward cross-validation

| Config | Learner | Fold-mean AUC | Pooled AUC [95% CI] | p (AUC ≤ 0.5) |
|---|---|---|---|---|
| `text_logreg` | logreg | 0.555 ± 0.019 | 0.552 [0.538, 0.567] | 0.000 |
| `combined_logreg` | logreg | 0.547 ± 0.016 | 0.547 [0.533, 0.562] | 0.000 |
| `full_raw768_xgb` | xgb | 0.548 ± 0.010 | 0.546 [0.529, 0.561] | 0.000 |
| `full_pca_logreg` | logreg | 0.545 ± 0.019 | 0.545 [0.531, 0.560] | 0.000 |
| `full_pca_xgb` **(selected)** | xgb | 0.543 ± 0.021 | 0.541 [0.526, 0.556] | 0.000 |
| `combined_xgb` | xgb | 0.543 ± 0.022 | 0.541 [0.526, 0.555] | 0.000 |
| `text_xgb` | xgb | 0.539 ± 0.013 | 0.536 [0.520, 0.550] | 0.000 |
| `financial_xgb` | xgb | 0.513 ± 0.027 | 0.516 [0.500, 0.531] | 0.023 |
| `financial_logreg` | logreg | 0.511 ± 0.029 | 0.513 [0.497, 0.528] | 0.049 |

Model selection: first config on the pre-declared ladder `full_pca_xgb → full_pca_logreg → combined_logreg → text_logreg` whose pooled AUC ≥ threshold and whose 95% CI excludes 0.5 → **`full_pca_xgb`**.

## Does it beat the financial-only baseline? (paired DeLong, pooled OOF)

Each row compares a config against `financial_logreg`.

| Config | ΔAUC vs baseline | p-value |
|---|---|---|
| `financial_xgb` | +0.003 | 0.728 |
| `text_logreg` | +0.039 | 0.000 |
| `text_xgb` | +0.023 | 0.033 |
| `combined_logreg` | +0.034 | 0.000 |
| `combined_xgb` | +0.028 | 0.002 |
| `full_raw768_xgb` | +0.033 | 0.001 |
| `full_pca_logreg` | +0.033 | 0.000 |
| `full_pca_xgb` | +0.029 | 0.002 |

## Single chronological 70/30 hold-out (the original project's protocol)

Train 4,300 rows (after embargo), test 1,853 rows from 2024-05-30.

| Config | AUC [95% CI] |
|---|---|
| `full_pca_xgb` | 0.550 [0.524, 0.576] |
| `financial_logreg` | 0.514 [0.488, 0.541] |

## Economic check: returns by predicted decile

Top-decile minus bottom-decile mean 3-day abnormal return: **+2.26 pp** (Welch t = 5.51, p = 0.000).

![AUC by config](auc_by_config.png)

![Decile returns](decile_returns.png)
