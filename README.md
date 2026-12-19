# ECRIE: Earnings Call & Risk Intelligence Engine

**Question:** does *how* management talks on an earnings call predict the stock's
next-3-day return relative to the S&P 500, beyond what the reported financials already say?

**Answer from 3,535 real S&P 500 earnings calls (2021–2025):** a little, but only a little.
The selected model reaches an out-of-sample **ROC-AUC of 0.530 (95% CI 0.510–0.551)**
under walk-forward validation. That's significantly better than a coin flip (p = 0.002), and calls
in its most bullish decile outperformed the most bearish decile by **+1.11 pp** over 3 days
(p = 0.03, before trading costs). Call language and reported financials carry about the
same amount of signal, and simple regularised models beat gradient boosting. Both are
typical of a market that prices earnings news quickly.

> Personal continuation of a team capstone (FSE 570, Arizona State University, Spring 2026).
> See [Acknowledgements](#acknowledgements) for what came from the original team project
> and what was rebuilt here.

![AUC by configuration](results/evaluation/auc_by_config.png)

---

## What it does

```
Hugging Face transcripts ─┐
yfinance prices ──────────┼─► clean ─► split management vs analyst speech ─► align each call
quarterly financials ─────┘     to the financials known *before* it and the 3-day price window after it
                                                   │
         ┌─────────────────────────────────────────┴───────────────────────────┐
         ▼                                  ▼                                  ▼
  FinBERT sentiment + 768-d        Loughran-McDonald tone,            34 financial items
  embedding (→ 16 PCA comps)       text statistics (55 features)      and ratios
         └─────────────────────────────────────────┬───────────────────────────┘
                                                   ▼
                    target: 1 if stock return − S&P 500 return over [t+1, t+3] > 0
                                                   ▼
         walk-forward CV ─► LangGraph agent picks a model via quality gates ─► model bundle
                                                   ▼
                    Streamlit dashboard: score any pasted transcript with the real model
```

## Results

All numbers are produced by `python ecrie.py evaluate`; the full report is
[`results/evaluation/REPORT.md`](results/evaluation/REPORT.md).

| Feature set | Logistic regression | XGBoost |
|---|---|---|
| Financial only | 0.524 [0.503, 0.545] | 0.503 [0.482, 0.522] |
| Text/sentiment only | 0.526 [0.506, 0.546] | 0.519 [0.500, 0.539] |
| Financial + text | **0.533** [0.513, 0.555] | 0.514 [0.494, 0.535] |
| + FinBERT embedding (16 PCA comps) | 0.530 [0.510, 0.551] ← *selected* | 0.515 [0.494, 0.535] |
| + FinBERT embedding (raw 768 dims) | n/a | 0.512 [0.491, 0.532] |

*Pooled out-of-fold ROC-AUC [95% bootstrap CI], 5-fold walk-forward CV, 3,150 out-of-fold predictions.*

**What I take from it**

1. **There is a small, statistically real signal.** The selected model's CI excludes 0.5.
   No feature set beats the financial-only baseline by a statistically significant margin
   (paired DeLong tests, all p > 0.19), so "language beats financials" isn't supported. They're comparable.
2. **Model complexity hurts.** XGBoost underperforms logistic regression on every feature
   set, and the raw 768-d embedding is worse than 16 principal components of it. With this
   little signal, flexible models fit noise.
3. **A single train/test split is misleading.** The same model scores 0.554 on the original
   project's single chronological 70/30 split but 0.530 under 5-fold walk-forward CV. One
   300-to-1,000-row test window moves AUC by ±0.03 on its own, which is why the headline
   number here is the walk-forward one.
4. **Raw scores are overconfident.** Calibration on out-of-fold predictions has a slope of
   ~0.07, so the dashboard shows Platt-calibrated probabilities (which stay near 50%) and
   ranks each call against historical calls.

### How the evaluation avoids fooling itself

- **No look-ahead.** Each call uses the latest financial statement dated *before* the call.
  Prices start at the last close before the call, and post-call prices never enter the features
  (`LEAK_COLUMNS` in [`src/models/pipeline.py`](src/models/pipeline.py) + a test enforcing it).
- **Walk-forward folds cut by date**, never shuffled. Same-day calls never straddle a fold,
  and an **embargo** drops training rows whose 3-day return window overlaps the test period.
- **All fitted preprocessing** (median imputation, scaling, the embedding PCA) lives inside a
  scikit-learn `Pipeline` and is re-fitted on every training fold.
- **Model choice is a pre-declared ladder**, not "best of N after peeking": try XGBoost + FinBERT
  first, then fall back to simpler models, and take the first one that passes the gate
  (AUC ≥ 0.52 *and* 95% CI excluding 0.5).
- **Uncertainty everywhere.** Every AUC carries a bootstrap CI; model comparisons use paired DeLong tests.

## The LangGraph agent

[`src/agentic/orchestrator.py`](src/agentic/orchestrator.py) runs the modelling stage as a
LangGraph `StateGraph` with quality gates, real branching and a bounded retry loop:

```
check_data ─ok─► check_features ─► evaluate_candidate ─pass─► train_final ─► report
   │  ▲                                  │      ▲
   │  └─ rebuild_dataset ◄─ missing      fail   └─ next_candidate
   └─ integrity / leakage failure ─► report (failed)
```

- **check_data:** row count, temporal integrity and leakage checks. A missing or too-small
  dataset routes to `rebuild_dataset` and loops back (at most `MAX_RETRIES` times); a leakage or
  integrity failure stops the run, because rebuilding can't fix a code bug.
- **check_features:** if FinBERT embeddings are missing or degenerate, every embedding
  model is removed from the candidate ladder.
- **evaluate_candidate ⇄ next_candidate:** a loop that runs in practice. On the current data
  XGBoost + FinBERT fails the gate (CI 0.494–0.535) and the agent falls back to logistic
  regression, which passes. See [`results/orchestration/latest_run.md`](results/orchestration/latest_run.md).
- **Checkpointing:** compiled with a LangGraph `MemorySaver` checkpointer. The per-step state
  history becomes the run's audit trail, and if a node crashes the run resumes from the last
  checkpoint instead of starting over (covered by a test).

The decisions are deterministic rules, not LLM calls, so every run is reproducible.

## Quick start

```bash
pip install -r requirements.txt
python ecrie.py list          # all stages
python ecrie.py app           # dashboard (works with just the committed model bundle)
```

Rebuilding everything from scratch (network access; FinBERT on CPU takes a while):

```bash
python ecrie.py collect       # tickers + prices + financials (yfinance), transcripts (Hugging Face)
python ecrie.py preprocess    # clean, segment speakers, normalise financials, align, quality report
python ecrie.py features      # FinBERT, Loughran-McDonald, integrate, build target
python ecrie.py evaluate      # walk-forward CV report -> results/evaluation/
python ecrie.py agent         # quality gates -> model selection -> models/ecrie_model.joblib
python -m pytest              # 35 tests; real-data checks skip if data/ is absent
```

Data lives in `data/` (git-ignored; point `ECRIE_DATA_DIR` elsewhere if you like).
Transcripts come from the public Hugging Face dataset
[`Bose345/sp500_earnings_transcripts`](https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts)
and are never committed.

## Repository layout

```
ecrie.py                    single CLI (replaces 37 run_phase*/verify_* scripts)
app.py                      Streamlit dashboard: real inference, backtest explorer, agent view
config.py                   paths, thresholds, model settings
src/data_collection/        tickers, prices, financial statements, transcript download
src/preprocessing/          cleaning, speaker segmentation, normalisation, temporal alignment
src/features/               FinBERT, Loughran-McDonald/text stats, integration, target
src/models/pipeline.py      feature groups, leakage guard, model configs, selection ladder
src/models/train_final.py   final fit + calibration -> self-contained model bundle
src/evaluation/             walk-forward CV, bootstrap CIs, DeLong test, report
src/inference/predictor.py  transcript text -> same features as training -> score + explanation
src/agentic/orchestrator.py LangGraph state machine
src/agentic/*_agent.py, agentic_optimizer.py, src/models/{baseline,xgboost}_models.py, model_validator.py
                            original course-project experiments, runnable as `legacy-*` stages
tests/                      pipeline, evaluation/statistics, agent routing, inference, data integrity
```

## Limitations

- **Speaker segmentation bug (known, not yet fixed):** the regex segmenter splits at the
  *first* Q&A marker. In about 26% of calls that's the operator's opening line ("a
  question-and-answer session will follow"), so management text collapses to the greeting
  and most of the call is dropped before the Loughran–McDonald and FinBERT features are computed.
  Inference reproduces this exactly (train/serve parity), so scores are consistent, but the
  text features are degraded for those calls. Fixing it means re-running segmentation, FinBERT
  and the evaluation.
- **FinBERT sees one ~510-token window per call** (just after the operator greeting), not the
  whole transcript, and its "management" and "analyst" sentiment are the same pass. Chunked,
  per-speaker encoding is the obvious next step, but it costs hours on CPU.
- **Financials:** the dashboard uses each ticker's latest snapshot in the training data, not
  the filing that was current on the date of a newly pasted call.
- **Three-day horizon only**, gross of trading costs. Survivorship: current S&P 500 constituents only.
- The speaker segmentation is regex-based and the Loughran–McDonald word lists are an
  abridged version of the full dictionary.

## Acknowledgements

This started as the FSE 570 capstone project at Arizona State University (Spring 2026), built by
Shalin N. Bhavsar, Ramanuja M. A. Krishna, Freya H. Shah, Kruthika Suresh and Harihara Y. Veldanda.
The data-collection, preprocessing and feature-extraction modules and the `legacy-*`
experiments come from that project. This repository is my continuation of it, with fresh
history. The new parts are the walk-forward evaluation with CIs and DeLong tests, the
leakage-guarded shared model pipeline, calibrated inference behind the dashboard, the
rewritten LangGraph agent, the single CLI, the test suite, and several data bug fixes. The
original team's dashboard UI isn't included; `app.py` here is a new, smaller dashboard.
