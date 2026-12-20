# ECRIE: Earnings Call & Risk Intelligence Engine

[![CI](https://github.com/Shalin056/Earning-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Shalin056/Earning-Intelligence/actions/workflows/ci.yml)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://earning-intelligence.streamlit.app)

**▶ Try it: [earning-intelligence.streamlit.app](https://earning-intelligence.streamlit.app)**
Pick a sample earnings call, click **Analyze**, and see how the model reads it.
(Free hosting: a scheduled job keeps it awake, but if you ever see a "wake up" button, click it and give it about a minute.)

📘 New here? The **[Handbook](docs/HANDBOOK.md)** explains every stage in plain English, with flowcharts.

**Question:** does *how* management talks on an earnings call predict the stock's
next-3-day return relative to the S&P 500, beyond what the reported financials already say?

**Answer from 6,156 real S&P 500 earnings calls (2021–2025):** a little, but only a little.
The selected model reaches an out-of-sample **ROC-AUC of 0.541 (95% CI 0.526–0.556)**
under walk-forward validation. That's significantly better than a coin flip (p < 0.001), and calls
in its most bullish decile outperformed the most bearish decile by **+2.26 pp** over 3 days
(p < 0.001, before trading costs). Call language carries clearly more signal than the reported
financials (text-only 0.552 vs 0.513 AUC; the gap survives a correction for the eight
comparisons), and gradient boosting does not beat plain logistic regression.
Both are typical of a market that prices earnings news quickly.

> Personal continuation of a team capstone (FSE 570, Arizona State University, Spring 2026).
> See [Acknowledgements](#acknowledgements) for what came from the original team project
> and what was rebuilt here.

![AUC by configuration](results/evaluation/auc_by_config.png)

---

## What it does

```
Hugging Face transcripts ─┐
yfinance prices ──────────┼─► clean ─► split management vs analyst speech ─► align each call
SEC EDGAR financials ─────┘     to the financials known *before* it and the 3-day price window after it
                                                   │
         ┌─────────────────────────────────────────┴───────────────────────────┐
         ▼                                  ▼                                  ▼
  FinBERT mgmt/analyst tone        Loughran-McDonald tone,            34 financial items
  + 768-d embedding (→ 16 PCA)     text statistics (59 features)      and ratios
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
| Financial only | 0.513 [0.497, 0.528] | 0.516 [0.500, 0.531] |
| Text/sentiment only | 0.552 [0.538, 0.567] | 0.536 [0.520, 0.550] |
| Financial + text | 0.547 [0.533, 0.562] | 0.541 [0.526, 0.555] |
| + FinBERT embedding (16 PCA comps) | 0.545 [0.531, 0.560] | **0.541** [0.526, 0.556] ← *selected* |
| + FinBERT embedding (raw 768 dims) | n/a | 0.546 [0.529, 0.561] |

*Pooled out-of-fold ROC-AUC [95% bootstrap CI], 5-fold walk-forward CV, 5,559 out-of-fold predictions.*

The selected model comes from a ladder fixed before looking at results (richest feature set first,
keep the first that clears the gate), so it is not the highest-scoring row. The top rows are
within each other's confidence intervals.

**What I take from it**

1. **There is a small, statistically real signal, and it comes from the language.** The
   selected model's CI excludes 0.5. Adding call language to the financials lifts AUC by
   +0.034 (paired DeLong p < 0.001); text alone does +0.039 (p < 0.001). Seven of the eight
   comparisons against the financial baseline stay significant after a Bonferroni correction
   (p < 0.006). Financials alone barely beat a coin flip (CI lower bound 0.497).
2. **Model complexity doesn't help.** XGBoost does not beat logistic regression on any feature
   set that includes text (0.536 vs 0.552 on text alone), and on financials alone the two are
   indistinguishable (p = 0.73). With this little signal, flexible models fit noise.
3. **A single train/test split is misleading.** On the original project's single chronological
   70/30 split gives 0.550 [0.524, 0.576] for the selected model against 0.514 [0.488, 0.541] for
   financials alone: the same story, but from one test window. One window of ~1,000 to 1,800
   rows moves AUC by ±0.03 on its own, which is why the headline number here is the walk-forward one.
4. **Raw scores are overconfident.** Calibration on out-of-fold predictions has a slope of
   ~0.27 (1.0 would be perfect), so the dashboard shows Platt-calibrated probabilities (which stay near 50%) and
   ranks each call against historical calls.
5. **Data bugs mattered more than model choice.** Fixing the two text-pipeline bugs below
   lifted text-only AUC from 0.526 to 0.534 and the decile spread from +1.11 to +1.47 pp
   (measured before the leak fix in point 6).
   Swapping learners never moved it that much.

6. **A subtle leak, now fixed, was flattering the financial features.** The financial
   columns used to be clipped, median-filled and scaled on every date at once, so the test
   period helped shape the training features. Those steps now run inside the model pipeline
   on each training fold. Financial-only AUC fell from 0.524 to 0.520; the text-based models
   were unaffected or slightly better.

### Text-pipeline bugs fixed in this version

Both were inherited from the original project and affected every text feature:

| Bug | Effect | Fix |
|---|---|---|
| The cleaner collapsed all newlines, then the segmenter split at the *first* Q&A keyword. In ~26% of calls that was the operator's intro ("a question-and-answer session will follow"). | Management text shrank to the greeting; median call length used was 3,600 words and 20.7% of calls had under 1,000. | Line structure is kept and speaker turns are parsed. Q&A starts at the operator's hand-over, and management's Q&A answers count as management speech. Median is now 8,674 words, and only 0.3% of calls fall under 1,000. |
| FinBERT's output was read as `[negative, neutral, positive]`, but `ProsusAI/finbert` is ordered `{0: positive, 1: negative, 2: neutral}`. | Every "sentiment" feature was mislabelled (management looked net-negative). | Probabilities are reordered by label name, with a regression test. |

FinBERT also now strips safe-harbor and non-GAAP boilerplate before choosing its window (it used
to land on the legal disclaimer), and it runs separate passes for management and analyst speech,
so `mgmt_`/`analyst_` sentiment and their divergence are real features instead of copies.

### How the evaluation avoids fooling itself

- **No look-ahead.** Each call uses the latest financial statement dated *before* the call.
  Prices start at the last close before the call, and post-call prices never enter the features
  (`LEAK_COLUMNS` in [`src/models/pipeline.py`](src/models/pipeline.py) + a test enforcing it).
- **Walk-forward folds cut by date**, never shuffled. Same-day calls never straddle a fold,
  and an **embargo** drops training rows whose 3-day return window overlaps the test period.
- **All fitted preprocessing** (outlier clipping, median imputation, scaling, the embedding PCA)
  lives inside a scikit-learn `Pipeline` and is re-fitted on every training fold. The data
  pipeline before it only does per-company forward fills, which use earlier filings only.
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
  XGBoost + FinBERT fails the gate (AUC 0.516 < 0.52) and the agent falls back to logistic
  regression, which passes. See [`results/orchestration/latest_run.md`](results/orchestration/latest_run.md).
- **Checkpointing:** compiled with a LangGraph `MemorySaver` checkpointer. The per-step state
  history becomes the run's audit trail, and if a node crashes the run resumes from the last
  checkpoint instead of starting over (covered by a test).

The decisions are deterministic rules, not LLM calls, so every run is reproducible.

## Quick start

```bash
pip install -r requirements.txt       # app only (pinned, CPU PyTorch)
python ecrie.py app                   # dashboard; needs only the committed model bundle
```

Rebuilding everything from scratch (network access; about 3 hours, mostly FinBERT on CPU):

```bash
pip install -r requirements-dev.txt   # app + pipeline + tests
python ecrie.py list          # all stages
python ecrie.py collect       # tickers + prices (yfinance), financials (SEC EDGAR + yfinance), transcripts (Hugging Face)
python ecrie.py preprocess    # clean, segment speakers, normalise financials, align, quality report
python ecrie.py features      # FinBERT, Loughran-McDonald, integrate, build target
python ecrie.py evaluate      # walk-forward CV report -> results/evaluation/
python ecrie.py agent         # quality gates -> model selection -> models/ecrie_model.joblib
python -m pytest              # 105 tests; real-data checks skip if data/ is absent
ruff check .                  # lint (CI runs both)
```

Data lives in `data/` (git-ignored; point `ECRIE_DATA_DIR` elsewhere if you like).
SEC EDGAR is free and needs no key, but it asks every program to identify itself: put
`ECRIE_SEC_CONTACT=Your Name you@example.com` in a `.env` file in the project folder
(git-ignored; it is only sent to sec.gov).
Transcripts come from the public Hugging Face dataset
[`Bose345/sp500_earnings_transcripts`](https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts)
and are never committed, except the 8 demo calls in [`samples/`](samples/) (MIT licence).

## Engineering

- **CI:** GitHub Actions lints the code (ruff) and runs the full test suite on every push and
  pull request, including a check that every dashboard page renders ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
- **Code style:** each pipeline step is a module of small, documented functions with a `run()`
  entry point. Steps raise on bad input; the stage runner ([`src/pipeline/stages.py`](src/pipeline/stages.py))
  is the one place that catches the error, and everything is logged to the console and
  `logs/pipeline.log`. Lint rules live in [`ruff.toml`](ruff.toml).
- **Deployment:** Streamlit Community Cloud redeploys automatically from `main`. The app needs
  only the model bundle and the code; FinBERT weights come from the Hugging Face Hub on first
  use. Everything runs on free tiers.
- **Always awake:** free apps sleep after 12 hours without visitors, so a scheduled GitHub Action
  opens the app every 6 hours and wakes it if needed
  ([`.github/workflows/keep_awake.yml`](.github/workflows/keep_awake.yml), [`scripts/keep_awake.py`](scripts/keep_awake.py)).
- **Input validation:** empty, too-short, repetitive, non-English, HTML, JSON and oversized
  input get a clear message (or are cleaned) instead of a misleading score ([`src/inference/input_check.py`](src/inference/input_check.py)).
  The limits come from the 6,869 real transcripts, so no real call is rejected.
- **Edge cases:** listed with how each is handled in the
  [Handbook](docs/HANDBOOK.md#5-edge-cases-and-how-theyre-handled), all covered by tests.

## Repository layout

```
ecrie.py                    single CLI (replaces 37 run_phase*/verify_* scripts)
app.py                      Streamlit dashboard: try it, results, backtest, how it works
config.py                   paths, thresholds, model settings
requirements.txt            pinned app runtime (what Streamlit Cloud installs)
requirements-dev.txt        + pipeline and test dependencies
.github/workflows/ci.yml    GitHub Actions: lint + tests on every push
.github/workflows/keep_awake.yml  GitHub Actions: keeps the free demo awake (every 6 hours)
scripts/keep_awake.py       opens the demo in a headless browser, wakes it if asleep
.streamlit/config.toml      upload limit, theme
docs/HANDBOOK.md            plain-English guide, flowcharts, system design, edge cases
samples/                    8 real transcripts for the live demo
models/ecrie_model.joblib   trained model bundle
results/                    evaluation report and the agent's latest run
src/data_collection/        tickers, prices, financial statements (SEC EDGAR + yfinance), transcripts
src/preprocessing/          cleaning, speaker segmentation, normalisation, temporal alignment
src/features/               FinBERT, Loughran-McDonald/text stats, integration, target
src/models/pipeline.py      feature groups, leakage guard, model configs, selection ladder
src/models/train_final.py   final fit + calibration -> self-contained model bundle
src/evaluation/             walk-forward CV, bootstrap CIs, DeLong test, report
src/inference/predictor.py  transcript text -> same features as training -> score + explanation
src/inference/input_check.py rejects input the model can't score, with a clear reason
src/inference/feature_names.py plain-English names for the dashboard's charts
src/agentic/orchestrator.py LangGraph state machine
tests/                      pipeline, statistics, agent routing, inference, edge cases, app pages
```

## Limitations

- **FinBERT sees one ~510-token window per speaker group** (management, analysts), after
  boilerplate is removed, not the whole transcript. Chunked encoding of every passage is the
  obvious next step, but it multiplies CPU time (currently ~1.5 s per call on a CPU; results
  are reused per call, so only new calls are ever recomputed).
- **Financials:** the dashboard uses each ticker's latest snapshot in the training data, not
  the filing that was current on the date of a newly pasted call. Statements are matched to a
  call by quarter-end date; a 10-Q can be filed a few days after the call, but its numbers are
  in the earnings release made at the call. EDGAR gives the first-reported value, so later
  restatements never leak in. 10 tickers (e.g. EA, WBD, BK) are not in SEC's ticker list and use
  Yahoo data only.
- **Three-day horizon only**, gross of trading costs. Survivorship: current S&P 500 constituents only.
- Speaker segmentation is rule-based (speaker-turn parsing, with a keyword fallback for
  unstructured text). Spot checks look right, but it isn't validated against hand labels.
  The Loughran–McDonald word lists are an abridged version of the full dictionary.

## Acknowledgements

This started as the FSE 570 capstone project at Arizona State University (Spring 2026), built by
Shalin N. Bhavsar, Ramanuja M. A. Krishna, Freya H. Shah, Kruthika Suresh and Harihara Y. Veldanda.
The data-collection, preprocessing and feature-extraction modules come from that project.
Its original modelling experiments were superseded by the walk-forward evaluation and
the agent here, and were removed from the code (they remain in the git history). This repository is my continuation of it, with fresh
history. The new parts are the walk-forward evaluation with CIs and DeLong tests, the
leakage-guarded shared model pipeline, calibrated inference behind the dashboard, the
rewritten LangGraph agent, the single CLI, the test suite, the speaker-segmentation and
FinBERT label-order fixes, and several smaller data bug fixes. The
original team's dashboard UI isn't included; `app.py` here is a new, smaller dashboard.
