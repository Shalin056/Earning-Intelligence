# ECRIE Handbook

A plain-English guide to every stage of the project: what it does, why it exists,
what goes in and what comes out. No finance or machine-learning background needed.

**Contents**
1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [Flowchart](#2-flowchart)
3. [Stage by stage](#3-stage-by-stage)
4. [System design](#4-system-design)
5. [Edge cases and how they're handled](#5-edge-cases-and-how-theyre-handled)
6. [Glossary](#6-glossary)
7. [Running it yourself](#7-running-it-yourself)

---

## 1. The idea in one minute

Every quarter, public companies hold an **earnings call**: managers present the results,
then stock analysts ask questions. The stock often moves sharply in the days after.

**The question:** can the *words* on the call (how confident, cautious or evasive people
sound) predict whether the stock does better or worse than the overall market (the
S&P 500) over the next 3 trading days?

**The answer from 6,156 real calls:** a little. The model is right more often than a coin
flip in a statistically reliable way (AUC 0.541, where 0.5 is a coin flip), but the edge
is small. Markets absorb earnings news quickly, so there isn't much left to predict.

**What makes the project trustworthy** is not the score but the process: no peeking at
the future, honest uncertainty ranges on every number, and the same code used for
training and for the live demo.

---

## 2. Flowchart

```mermaid
flowchart TD
    subgraph S1["1. Collect"]
        A1["S&P 500 tickers<br/>+ daily prices<br/>(yfinance)"]
        A2["Quarterly financial<br/>statements<br/>(SEC EDGAR)"]
        A3["6,869 call transcripts<br/>(Hugging Face)"]
    end

    subgraph S2["2. Preprocess"]
        B1["Clean text<br/>remove boilerplate"]
        B2["Split speakers<br/>management vs analysts"]
        B3["Financial ratios<br/>fill gaps per company"]
        B4["Align each call with the<br/>financials known BEFORE it<br/>and prices AFTER it"]
        B5["Quality report"]
    end

    subgraph S3["3. Features"]
        C1["FinBERT<br/>tone + 768-number<br/>meaning vector"]
        C2["Word-list tone<br/>+ text statistics"]
        C3["Merge into one table<br/>6,156 calls"]
        C4["Target: did the stock<br/>beat the S&P 500<br/>over 3 days?"]
    end

    subgraph S4["4. Model"]
        D1["Walk-forward evaluation<br/>9 model setups<br/>confidence intervals"]
        D2{"LangGraph agent<br/>quality gates"}
        D3["Train final model<br/>+ calibrate"]
        D4[("Model bundle<br/>ecrie_model.joblib")]
    end

    subgraph S5["5. Serve"]
        E1["Streamlit app<br/>check input → same features<br/>→ score + explanation"]
    end

    A3 --> B1 --> B2 --> B4
    A2 --> B3 --> B4
    A1 --> B4
    B4 --> B5
    B4 --> C1 & C2
    C1 & C2 --> C3 --> C4 --> D1 --> D2
    D2 -- "candidate passes" --> D3 --> D4 --> E1
    D2 -- "fails: try simpler model" --> D2
```

Two halves:

- **Offline pipeline (stages 1–4)** runs on a laptop with `python ecrie.py ...`. It takes
  about 2 hours end to end, mostly FinBERT on the CPU, and produces one file: the model bundle.
- **Online app (stage 5)** only needs that bundle plus the code. It's what the public demo runs.

---

## 3. Stage by stage

Every stage is one command: `python ecrie.py <stage>`. `python ecrie.py list` shows them all.

### Stage 1: Collect the data

| Step | What it does | Output |
|---|---|---|
| `collect-market` | Gets the list of S&P 500 companies and their daily stock prices, plus the S&P 500 index itself. | `data/raw/market/` |
| `collect-financials` | Gets each company's recent quarterly income statement, balance sheet and cash-flow statement from Yahoo Finance (only the last few quarters, and the older ones are full-year totals). | `data/raw/financial/` |
| `collect-sec` | Gets every quarterly report a company has filed with the US regulator (SEC EDGAR; free, needs a contact email in `.env`). Quarters are rebuilt from the filings (a quarter = year-to-date minus the previous year-to-date) using the first-reported figures. Yahoo is used only for quarters EDGAR lacks. | `data/raw/financial/sec_financial_features.csv` |
| `download-transcripts` | Downloads real call transcripts from a public Hugging Face dataset (recent S&P 500 calls). | `data/raw/transcripts/transcripts_full.json` |

**Why:** we need the words (transcripts), the company's numbers (financials), and what the
stock did afterwards (prices).

Code: [`src/data_collection/`](../src/data_collection/)

### Stage 2: Preprocess

| Step | What it does, simply |
|---|---|
| `clean` | Removes junk such as "this call is being recorded" lines and odd spacing, but keeps one speaker per paragraph. |
| `segment` | Works out **who is speaking**. Everything managers say (prepared remarks *and* their answers) becomes *management text*; the analysts' questions become *analyst text*. The Q&A starts where the operator hands over to the first analyst. |
| `normalize` | Computes ratios such as profit margin, debt-to-equity and return on assets from the raw dollar amounts, and carries each company's last known value forward to fill gaps. It does **not** clip or scale anything: those steps learn from the data, so they happen later, inside the model, on each training period only. |
| `align` | Matches every call to the **latest financial statement published before the call** and to the stock prices **just before and 3 trading days after** it. Calls that can't be matched are dropped (6,869 → 6,156). |
| `quality` | Writes a report: missing values, a look-ahead check, the spread of returns, and how many calls survived each step. |

**Why align so carefully?** If the model could see a financial report published *after* the
call, it would be cheating ("look-ahead bias") and the results would be fake.

Code: [`src/preprocessing/`](../src/preprocessing/)

### Stage 3: Turn text into numbers (features)

A model can't read; it needs numbers. Each call becomes one row of about 860 numbers.

| Step | What it measures |
|---|---|
| `finbert` | **FinBERT** is a language model trained on financial text. For management speech and analyst speech separately it outputs how positive, neutral and negative the tone is. It also outputs 768 numbers that summarise the *meaning* of what management said. Legal disclaimers are removed first so they don't drown out the real content. |
| `nlp` | Counts words from finance word lists modelled on Loughran–McDonald: positive, negative, uncertain, litigious, constraining. Also length, sentence length, vocabulary variety and the number of questions. |
| `integrate` | Joins text features, FinBERT features and the 34 financial numbers into one table. |
| `target` | Computes the answer we want to predict: the stock's 3-day return **minus** the S&P 500's 3-day return (the "abnormal return"). Label = 1 if positive (the stock beat the market), else 0. About 49% of calls are 1. |

Output: `data/final/final_dataset.csv` (6,156 rows).
Code: [`src/features/`](../src/features/)

### Stage 4: Evaluate, choose and train a model

**`evaluate`: test fairly.** Nine model setups are compared (financial numbers only, text
only, both, with and without FinBERT's meaning vector; logistic regression vs XGBoost).

They're tested with **walk-forward validation**: sort the calls by date, train on the past,
test on the next period, move forward, repeat 5 times. That mimics real life, where you
only ever know the past. An **embargo** removes training calls whose 3-day window overlaps
the test period, so nothing leaks across the boundary. Anything that learns from the data
(clipping extreme values, filling gaps with medians, scaling, compressing the FinBERT vector)
is re-learned from each training period alone, so the test period never shapes it.

Every score gets a **95% confidence interval** (by re-sampling the results 2,000 times),
and setups are compared with a **DeLong test** (is the difference real, or luck?).
Output: [`results/evaluation/REPORT.md`](../results/evaluation/REPORT.md).

**`agent`: choose and train, with guard rails.** A small **LangGraph** state machine runs:

```mermaid
flowchart LR
    check_data -- ok --> check_features --> evaluate_candidate
    check_data -- "missing / too small" --> rebuild_dataset --> check_data
    check_data -- "leakage found" --> report
    evaluate_candidate -- "fails the gate" --> next_candidate --> evaluate_candidate
    evaluate_candidate -- passes --> train_final --> report
```

- **check_data:** enough rows? dates in order? no future information in the features?
- **check_features:** are the FinBERT numbers usable? If not, drop models that need them.
- **evaluate_candidate:** try models from most to least complex; the first one to pass the
  gate (AUC ≥ 0.52 *and* confidence interval above 0.5) wins. Today XGBoost fails and
  logistic regression passes.
- **train_final:** train the winner on all data, **calibrate** its probabilities (raw
  scores were overconfident), and save everything into `models/ecrie_model.joblib`.

The agent uses fixed rules, not an AI model, so every run gives the same result. Its
checkpoints let a crashed run resume where it stopped.

Code: [`src/evaluation/`](../src/evaluation/), [`src/models/`](../src/models/), [`src/agentic/orchestrator.py`](../src/agentic/orchestrator.py)

### Stage 5: The app

`app.py` is a Streamlit website with four pages:

| Page | What you can do |
|---|---|
| 🔎 **Try it** | Pick one of 8 sample calls (or paste / upload your own) and click **Analyze**. You get the call's rank among 5,559 past calls, a calibrated probability, the features that pushed the score up or down, and management's vs analysts' tone. |
| 📊 **Results** | How each model setup scored, with confidence intervals, and what that means. |
| 📈 **Backtest** | Every past prediction the model made on calls it hadn't seen, filterable by company. |
| ⚙️ **How it works** | The pipeline and the agent's last run. |

When you click Analyze, the app runs **exactly the same code** as the training pipeline
(clean → split speakers → word lists → FinBERT) so its numbers match what the model learned
from. This was checked on real calls: the features match to within 0.000001.

Code: [`app.py`](../app.py), [`src/inference/`](../src/inference/)

---

## 4. System design

```mermaid
flowchart LR
    subgraph offline["Offline (laptop, run occasionally)"]
        P["ecrie.py pipeline"] --> B[("model bundle<br/>+ results files")]
    end
    B -- "committed to git" --> G["GitHub repo"]
    G -- "every push" --> CI["GitHub Actions<br/>lint + 105 tests"]
    KA["GitHub Actions<br/>keep-awake, every 6 h"] -- "visits" --> SC
    G -- "auto-redeploy" --> SC["Streamlit Community Cloud"]
    HF["Hugging Face Hub"] -- "FinBERT weights,<br/>downloaded once" --> SC
    U["Visitor"] --> SC
```

| Decision | Why |
|---|---|
| **Pipeline and app are separate.** The app only reads the model bundle and result files. | The app starts fast and doesn't need the 700 MB dataset or network access to price data. |
| **One self-contained model bundle** (model, calibration, per-ticker financials, reference scores, metrics, library versions). | One file to version, ship and load; nothing can go out of sync. |
| **Same code for training and serving** (shared `finbert_inputs`, cleaner, segmenter). | Prevents "train/serve skew", a common silent bug where the live model sees differently prepared data. |
| **Input checks before scoring** ([`input_check.py`](../src/inference/input_check.py)). | The model only knows English earnings calls; anything else gets a clear message, not a fake-confident score. |
| **Caching.** FinBERT and the model load once per server (`st.cache_resource`); repeated scores are cached (`st.cache_data`, max 32 entries). | The first analysis takes about 30 seconds (download + load); later ones take about 1 second. Memory stays bounded. |
| **Caches tied to file contents and code.** Every cached model, result file and score is keyed by a fingerprint (MD5) of the file it came from; the model and FinBERT objects also by a fingerprint of the code in `src/`. Each loaded model is kept once. | Streamlit keeps caches in memory across redeploys; without this, a newly pushed model or code change kept serving the old objects until a reboot. |
| **Stateless app.** No database and no user accounts; results live in the browser session only. | Nothing to secure or pay for, and any number of visitors can use it. |
| **Pinned dependencies + CPU-only PyTorch.** | The saved model loads with exactly the library versions it was trained with; CPU PyTorch is about 2 GB smaller than the default GPU build. |
| **CI on every push** (GitHub Actions). | The code is linted and tested automatically, including a check that every app page renders. |
| **Errors stop the run, loudly.** Each step raises on bad input; the stage runner logs the full error to the console and `logs/pipeline.log` and exits with an error code. | A half-finished step can't silently feed bad data to the next one. |
| **Free hosting.** GitHub (public repo), GitHub Actions (free for public repos), Streamlit Community Cloud (free), Hugging Face Hub (free model download). | Total cost: $0. |
| **Kept awake on a schedule** ([`keep_awake.yml`](../.github/workflows/keep_awake.yml)). A free GitHub Action opens the app every 6 hours in a headless browser and clicks "wake up" if needed. | Recruiters land on a working app instead of a one-minute wake-up screen, at no cost. |
| **Configuration in one place** ([`config.py`](../config.py)); data location can be overridden with `ECRIE_DATA_DIR`. | Paths and thresholds aren't scattered through the code. |

**Known limits of the free hosting:** the app sleeps after 12 hours without visitors, which
the keep-awake job prevents. GitHub pauses scheduled jobs after 60 days without commits; if
that happens, re-enable it from the repository's Actions tab. Memory is capped at
about 2.7 GB; the app uses about 0.9 GB.

---

## 5. Edge cases and how they're handled

### What a visitor might type into the app

| Case | What happens |
|---|---|
| Empty box, or only spaces | Clicking Analyze asks you to pick a sample or paste a transcript first. (The button is never greyed out, so the first click after pasting always works.) |
| A word, a sentence, anything under 200 words | Message: too short to be an earnings call (real calls have 264 to 40,000 words). |
| 200 to 1,000 words | Scored, with a warning that it's shorter than 99% of training calls. |
| Numbers only, symbols, another language | Message: doesn't look like an English earnings-call transcript. (Detected by the share of very common English words: at least 22% in every real call, while the cutoff is 15%.) |
| The same word or sentence pasted over and over | Message: the text repeats itself, so it can't be a real call. (Real calls use 145 or more different words; the cutoff is 100.) |
| A pasted web page (HTML), including tables and `&amp;`-style codes | Tags and scripts are stripped and codes turned back into characters, then it's scored, with a note. |
| A pasted JSON sample file (like the ones in `samples/`) | The transcript text is taken out of the JSON and scored, with a note. |
| Invisible control characters (for example null bytes from a bad copy) | Removed before scoring. |
| Text longer than any real call (> 300,000 characters) | Cut to 300,000 characters, with a note. |
| Windows line endings, odd spacing, emoji, curly quotes | Normalised; the score is identical to the clean version. |
| No speaker line breaks (one big paragraph) | A keyword fallback splits management and analysts, with a note that the split is approximate. |
| A transcript with no Q&A section | Analyst tone is left empty and filled with a typical value; still scored. |
| Unknown ticker, lowercase ticker, extra spaces, or none | Case and spaces are ignored; unknown or none means typical financial values are used, and the app shows "Financials as of: none". |
| Uploaded file in UTF-8, UTF-16 (Windows "Unicode") or an old Windows encoding | Detected and read correctly; files over 5 MB are refused by Streamlit. |
| Backtest filtered to one or two companies (fewer than 20 calls) | The charts are replaced by a note and the calls are still listed, instead of drawing a meaningless curve. |
| Switching sample after a result | The old result is hidden; results only show for the input that produced them. |
| FinBERT download fails (network) | Friendly error asking to retry; the app doesn't crash. |
| Missing model bundle or result files | Each page shows what to run instead of crashing. |

### What can go wrong in the data pipeline

| Case | What happens |
|---|---|
| Future information in the features | A leakage test fails and the agent stops the run (rebuilding can't fix a code bug). |
| Financial statement older than 120 days | Kept, but counted and reported as "stale" (19 calls now that SEC EDGAR provides true quarterly statements; it was 586 with Yahoo alone). Older than 180 days: dropped (52 calls). |
| Missing or infinite feature values | Replaced with the training median; extreme values are clipped to the training 1st / 99th percentile. Both are learned from the training period only. |
| Too few dates for 5 walk-forward folds | Clear error instead of silently empty folds. |
| A training window where every call has the same outcome | Clear error instead of a crash inside the model. |
| Confidence interval with only one outcome class | Clear error (it used to crash with an IndexError). |
| Dataset missing or too small | The agent rebuilds it, at most twice, then stops and reports. |
| An aligned call that uses information from after the call | The align step refuses to save and stops with an error. |
| A pipeline step fails (missing file, download error) | The run stops at that step, logs the full error and exits with an error code. |
| Saved FinBERT features no longer match the calls | They are recomputed (they are reused only when they cover exactly the same calls). |

All of these have automated tests in [`tests/`](../tests/).

---

## 6. Glossary

| Term | Meaning |
|---|---|
| **Abnormal return** | Stock return minus market (S&P 500) return over the same days. Removes "the whole market went up" from the picture. |
| **AUC** | How well a model ranks winners above losers. 0.5 = coin flip, 1.0 = perfect. 0.541 is small but real. |
| **Confidence interval (CI)** | The range the true score probably lies in. If the whole range is above 0.5, the signal is unlikely to be luck. |
| **Walk-forward validation** | Train on the past, test on the next period, step forward. The honest way to test anything time-based. |
| **Embargo** | A gap between training and test data so overlapping return windows can't leak information. |
| **DeLong test** | A statistical test of whether one model's AUC is really higher than another's. |
| **FinBERT** | A version of Google's BERT language model fine-tuned on financial news to read tone. |
| **Embedding** | A list of numbers (here 768) summarising the meaning of a piece of text; similar texts get similar numbers. PCA squeezes it down to 16. |
| **Loughran–McDonald** | Word lists built for finance (for example, "liability" isn't negative in finance the way it is in everyday English). |
| **Logistic regression / XGBoost** | A simple, robust model vs a powerful but more data-hungry one. With weak signals the simple one usually wins, as it does here. |
| **Calibration (Platt scaling)** | Adjusting raw scores so "60%" really means about 60% of such calls beat the market. |
| **Percentile rank** | Where a call's score sits among past calls. 90th = more bullish than 90% of them. |
| **LangGraph** | A library for building step-by-step workflows (state machines) with branching, loops and checkpoints. |
| **CI** | Continuous integration: tests run automatically on every code change. |

---

## 7. Running it yourself

```bash
git clone https://github.com/Shalin056/Earning-Intelligence.git
cd Earning-Intelligence
pip install -r requirements.txt        # app only
streamlit run app.py                   # opens http://localhost:8501
```

To rebuild the dataset and model from scratch (about 2 hours, mostly FinBERT on CPU):

```bash
pip install -r requirements-dev.txt
python ecrie.py collect      # download data
python ecrie.py preprocess   # clean, split speakers, align
python ecrie.py features     # FinBERT, word lists, target
python ecrie.py evaluate     # walk-forward report
python ecrie.py agent        # pick, train and save the model
python -m pytest             # run the tests
ruff check .                 # check code style
```
