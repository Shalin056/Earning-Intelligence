"""
ECRIE dashboard. Every number here comes from the trained model bundle and the
walk-forward evaluation outputs; nothing is simulated.

Pages: Try it (score a call) · Results · Backtest · How it works

    python ecrie.py app        (or: streamlit run app.py)
"""

from __future__ import annotations

import json
import logging
from itertools import pairwise

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import EVALUATION_DIR, MODEL_BUNDLE_PATH, PROJECT_ROOT, RESULTS_DIR
from src.inference.feature_names import friendly_name
from src.inference.fingerprint import code_fingerprint, file_fingerprint

st.set_page_config(page_title="ECRIE — Earnings Call Intelligence", page_icon="📈", layout="wide")

log = logging.getLogger(__name__)

TEAL, RED, GREY = "#2a9d8f", "#c0392b", "#8aa1b4"
SAMPLES_DIR = PROJECT_ROOT / "samples"
RUN_PATH = RESULTS_DIR / "orchestration" / "latest_run.json"
REPO_URL = "https://github.com/Shalin056/Earning-Intelligence"
HANDBOOK_URL = f"{REPO_URL}/blob/main/docs/HANDBOOK.md"


EVAL_PATH = EVALUATION_DIR / "cv_results.json"
OOF_PATH = EVALUATION_DIR / "oof_predictions.csv"


# ── Loaders ────────────────────────────────────────────────────────────
# Streamlit keeps cached values in memory across redeploys. Each loader takes a
# fingerprint of what it reads (and, for objects built from our classes, of the
# code), so anything new pushed to GitHub is used straight away.
@st.cache_data
def load_eval(version: str) -> dict | None:
    return json.loads(EVAL_PATH.read_text()) if EVAL_PATH.exists() else None


@st.cache_data
def load_oof(version: str) -> pd.DataFrame | None:
    return pd.read_csv(OOF_PATH, parse_dates=["transcript_date"]) if OOF_PATH.exists() else None


@st.cache_resource(show_spinner="Loading model…", max_entries=1)   # one copy in memory
def load_predictor(version: str):
    from src.inference.predictor import EarningsCallPredictor

    return EarningsCallPredictor(MODEL_BUNDLE_PATH) if MODEL_BUNDLE_PATH.exists() else None


@st.cache_resource(show_spinner="Loading FinBERT (first run downloads ~440 MB)…", max_entries=1)
def load_featurizer(code_version: str):
    from src.inference.predictor import TranscriptFeaturizer

    f = TranscriptFeaturizer()
    _ = f.encoder  # force the model load inside this cached call
    return f


@st.cache_data
def load_samples() -> dict[str, dict]:
    """Sample calls shipped with the repo, keyed by a readable label."""
    out = {}
    for p in sorted(SAMPLES_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[f"{d.get('company_name', d['ticker'])} ({d['ticker']}) · {d['quarter']}"] = d
    return out


@st.cache_data(max_entries=32, show_spinner=False)
def score_call(text: str, ticker: str, model_version: str):
    """Score one transcript. Cached, so re-running the same call is instant.
    model_version (model file + code fingerprint) is part of the cache key,
    so a new model or new code never reuses old scores."""
    predictor.featurizer = load_featurizer(CODE_VERSION)
    return predictor.predict_text(text, ticker)


CODE_VERSION = code_fingerprint(PROJECT_ROOT / "src")
MODEL_VERSION = f"{file_fingerprint(MODEL_BUNDLE_PATH)}-{CODE_VERSION}"
evaluation = load_eval(file_fingerprint(EVAL_PATH))
oof = load_oof(file_fingerprint(OOF_PATH))
predictor = load_predictor(MODEL_VERSION)
selected = evaluation["production_config"] if evaluation else None


def ordinal(n: float) -> str:
    """12 -> '12th', 21 -> '21st'."""
    n = round(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def decile_text(dec: dict) -> str:
    if not dec:
        return ""
    spread, p = dec["top_minus_bottom"] * 100, dec["p_value"]
    if p < 0.05 and spread > 0:
        means = [d["mean"] for d in dec["by_decile"]]
        rises = sum(b > a for a, b in pairwise(means))
        return (f"- **A modest economic spread.** Calls in the model's most bullish decile beat "
                f"the most bearish decile by **{spread:+.2f} pp** of 3-day abnormal return "
                f"({fmt_p(p).replace('p', 'Welch p')}). The deciles rise in {rises} of "
                f"{len(means) - 1} steps. It's gross of trading costs and one test among "
                "several, so treat it as suggestive, not as a strategy.")
    return (f"- **No reliable economic spread.** Top-minus-bottom decile abnormal return: "
            f"{spread:+.2f} pp (p = {p:.2f}).")


# ── Pages ──────────────────────────────────────────────────────────────
def page_overview():
    st.title("Earnings Call & Risk Intelligence Engine")
    st.caption("Does what management says on an earnings call predict the stock's "
               "3-day return relative to the S&P 500?")
    if not evaluation:
        st.warning("No evaluation results yet. Run `python ecrie.py evaluate`.")
        return
    d, cfg = evaluation["dataset"], evaluation["configs"][selected]["pooled"]
    cards = [("Earnings calls", f"{d['rows']:,}", f"{d['tickers']} S&P 500 tickers"),
             ("Period", f"{d['date_min'][:4]}–{d['date_max'][2:4]}",
              f"{d['date_min']} → {d['date_max']}"),
             ("Out-of-sample AUC", f"{cfg['auc']:.3f}",
              f"95% CI {cfg['ci_low']:.3f}–{cfg['ci_high']:.3f}"),
             ("Features", f"{sum(d['n_features'].values())}",
              f"{d['n_features']['financial']} financial · {d['n_features']['text']} text · "
              f"{d['n_features']['embedding']} FinBERT")]
    for col, (label, value, note) in zip(st.columns(4), cards, strict=True):
        col.metric(label, value)
        col.caption(note)

    st.subheader("How well does each feature set predict? (walk-forward CV)")
    rows = sorted(evaluation["configs"].items(), key=lambda kv: kv[1]["pooled"]["auc"])
    names = [k for k, _ in rows]
    auc = np.array([v["pooled"]["auc"] for _, v in rows])
    lo = auc - np.array([v["pooled"]["ci_low"] for _, v in rows])
    hi = np.array([v["pooled"]["ci_high"] for _, v in rows]) - auc
    fig = go.Figure(go.Bar(x=auc, y=names, orientation="h",
                           marker_color=[TEAL if n == selected else GREY for n in names],
                           error_x=dict(type="data", array=hi, arrayminus=lo),
                           hovertemplate="%{y}: AUC %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0.5, line_dash="dash", line_color=RED, annotation_text="coin flip")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(range=[0.46, max(0.58, auc.max() + hi.max() + 0.01)],
                                 title="Pooled out-of-fold ROC-AUC with 95% CI"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("What this means")
    best_text = evaluation["configs"].get("text_logreg", {}).get("pooled", {})
    best_fin = evaluation["configs"].get("financial_logreg", {}).get("pooled", {})
    dec = evaluation.get("deciles", {})
    aucs = {k: v["pooled"]["auc"] for k, v in evaluation["configs"].items()}
    lr = max(v for k, v in aucs.items() if k.endswith("logreg"))
    xg = max(v for k, v in aucs.items() if k.endswith("xgb"))
    with_text = [v for k, v in aucs.items() if not k.startswith("financial")]
    spread = max(with_text) - min(with_text)
    complexity = (
        f"- **Model choice barely matters.** Best logistic regression {lr:.3f} vs best XGBoost "
        f"{xg:.3f}; every config that uses call text lands within {spread:.3f} AUC of the "
        "others, with overlapping confidence intervals. With this little signal, the features "
        "set the ceiling, not the learner.")
    versus = evaluation["comparisons"].get("text_logreg_vs_financial_logreg", {})
    if versus.get("p_value", 1) < 0.05:
        language = (f"- **Call language carries more signal than reported financials.** "
                    f"Text-only AUC {best_text.get('auc', float('nan')):.3f} vs financial-only "
                    f"{best_fin.get('auc', float('nan')):.3f} ({fmt_p(versus['p_value'])}, "
                    "paired DeLong test).")
    else:
        language = (f"- **Call language holds about as much signal as reported financials.** "
                    f"Text-only AUC {best_text.get('auc', float('nan')):.3f} vs financial-only "
                    f"{best_fin.get('auc', float('nan')):.3f}; the difference isn't "
                    "statistically significant (see the evaluation report).")
    st.markdown(f"""
- **The signal is real but small.** The selected model (`{selected}`) scores AUC
  **{cfg['auc']:.3f}** on {evaluation['cv']['oof_rows']:,} calls it never trained on; the
  95% CI excludes a coin flip ({fmt_p(cfg['p_value_vs_random'])}). That's consistent with
  how efficient markets are around earnings: there's very little left to predict.
{language}
{complexity}
{decile_text(dec)}
""")
    if dec:
        dd = pd.DataFrame(dec["by_decile"])
        fig2 = px.bar(dd, x="decile", y=dd["mean"] * 100,
                      labels={"y": "Mean 3-day abnormal return (%)", "decile": "Predicted decile"},
                      color=dd["mean"] > 0, color_discrete_map={True: TEAL, False: RED})
        fig2.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)


def page_analyze():
    st.title("Score an earnings call")
    st.markdown("**1.** Pick a sample call, or paste / upload your own transcript  \n"
                "**2.** Click **Analyze**  \n"
                "**3.** See how the model ranks the call and which signals drove the score")
    if predictor is None:
        st.error("No trained model found. Run `python ecrie.py agent` (or `train`).")
        return

    samples = load_samples()
    sources = (["Sample call"] if samples else []) + ["Paste text", "Upload a file"]
    source = st.radio("Transcript source", sources, horizontal=True)
    text, ticker = "", ""
    if source == "Sample call":
        choice = st.selectbox("Sample call", list(samples))
        text, ticker = samples[choice]["full_text"], samples[choice]["ticker"]
        with st.expander("Read the transcript"):
            st.text(text[:6000] + ("…" if len(text) > 6000 else ""))
    else:
        if source == "Paste text":
            text = st.text_area("Transcript text", height=240,
                                placeholder="Paste a full English earnings-call transcript…")
        else:
            upload = st.file_uploader("Transcript file (.txt or .json, up to 5 MB)",
                                      type=["txt", "json"])
            if upload is not None:
                from src.inference.input_check import read_upload

                text = read_upload(upload.getvalue())
        picked = st.selectbox("Company ticker (optional, adds its latest financials)",
                              ["(unknown)", *predictor.known_tickers],
                              help="Only S&P 500 tickers in the training data are listed.")
        ticker = "" if picked == "(unknown)" else picked

    # The button is never disabled: a pasted text only reaches the app when the box loses
    # focus, so a disabled button would swallow the first click after pasting.
    clicked = st.button("Analyze", type="primary")
    if clicked and not text.strip():
        st.warning("Pick a sample call, or paste or upload a transcript first.")
    elif clicked:
        try:
            with st.spinner("Cleaning → splitting speakers → FinBERT → scoring "
                            "(the first run also loads FinBERT, about 30 seconds)…"):
                result = score_call(text, ticker, MODEL_VERSION)
            st.session_state["result"] = ((text, ticker), result)
        except ValueError as e:          # input the model can't score: say why
            st.session_state.pop("result", None)
            st.warning(str(e))
        except Exception as e:           # e.g. FinBERT download failed
            log.exception("Scoring failed")  # full details go to the server log
            st.session_state.pop("result", None)
            st.error(f"Something went wrong while scoring ({type(e).__name__}). "
                     "Please try again in a minute.")
    # Keep the last result on screen while the user explores, but only for the same input.
    saved = st.session_state.get("result")
    if saved and saved[0] == (text, ticker):
        show_result(saved[1])


def show_result(pred):
    """Render one prediction: headline numbers, verdict, drivers and tone."""
    st.divider()
    for w in pred.diagnostics.get("warnings", []):
        st.warning(w)
    c = st.columns(3)
    if pred.percentile is not None:
        past = f"{evaluation['cv']['oof_rows']:,}" if evaluation else "the"
        c[0].metric("Percentile vs past calls", ordinal(pred.percentile),
                    help=f"Where this call's score sits among {past} past "
                         "calls the model was tested on. 90th = more bullish than 90% of them.")
    c[1].metric("Chance to beat S&P 500", f"{pred.probability:.1%}",
                help="Calibrated probability that the stock beats the S&P 500 over the next "
                     "3 trading days. It stays close to 50% because the signal is weak.")
    c[2].metric("Financials as of", pred.financials_as_of or "none",
                help="Latest financial statement for the ticker in the training data. "
                     "With no ticker, typical values are used.")
    rank = pred.percentile if pred.percentile is not None else 50
    tilt = ("among the more bullish of" if rank >= 80 else "among the more bearish of" if rank <= 20
            else "in the middle of")
    auc = (predictor.bundle.get("cv_metrics") or {}).get("pooled", {}).get("auc", 0.53)
    st.info(f"**Verdict:** this call scores {tilt} the past calls. The model's out-of-sample "
            f"accuracy (AUC ≈ {auc:.2f}) is only a little better than a coin flip, so read this "
            "as a weak tilt, not a forecast. Not investment advice.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("What drove this score")
        st.caption("Green bars pushed the score up (bullish), red bars pushed it down (bearish).")
        top = pred.contributions.head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["contribution"], y=[friendly_name(f) for f in top["feature"]],
                               orientation="h", customdata=top["feature"],
                               hovertemplate="%{y}<br>model column: %{customdata}"
                                             "<br>push: %{x:+.3f}<extra></extra>",
                               marker_color=[TEAL if v > 0 else RED for v in top["contribution"]]))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="← bearish · bullish →")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Tone of the call")
        tones = {"Management": pred.diagnostics["finbert"],
                 "Analysts": pred.diagnostics.get("finbert_analyst")}
        rows = [{"speaker": who, "tone": k, "share": v}
                for who, t in tones.items() if t for k, v in t.items()]
        fig_t = px.bar(pd.DataFrame(rows), x="share", y="speaker", color="tone", orientation="h",
                       color_discrete_map={"positive": TEAL, "negative": RED, "neutral": GREY},
                       category_orders={"tone": ["positive", "neutral", "negative"]})
        fig_t.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%",
                            legend=dict(orientation="h", y=-0.35),
                            xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig_t, use_container_width=True)
        st.caption("FinBERT (a finance-tuned language model) reads management's and analysts' "
                   "speech separately, with legal disclaimers removed.")
        st.write(f"Management words: **{pred.diagnostics['management_words']:,}** · "
                 f"Analyst words: **{pred.diagnostics['analyst_words']:,}**")


def page_backtest():
    st.title("Backtest explorer")
    if oof is None:
        st.warning("Run `python ecrie.py evaluate` first.")
        return
    col = f"p_{selected}"
    st.caption(f"Out-of-fold predictions of `{selected}`: each call was scored by a model "
               "trained only on earlier calls.")
    tick = st.multiselect("Filter tickers", sorted(oof.ticker.unique()))
    view = oof[oof.ticker.isin(tick)] if tick else oof

    if len(view) < 20:  # too few calls to draw a meaningful calibration curve
        st.info(f"Only {len(view)} calls match this filter, too few for the charts. "
                "Add more tickers or clear the filter. The calls are listed below.")
    else:
        backtest_charts(view, col)

    columns = ["ticker", "quarter", "transcript_date", col, "abnormal_return", "label_binary"]
    show = view[columns].copy()
    show["transcript_date"] = show["transcript_date"].dt.date
    show = show.rename(columns={col: "predicted_p", "label_binary": "beat_sp500"})
    st.dataframe(show.sort_values("transcript_date", ascending=False), use_container_width=True,
                 height=360, hide_index=True,
                 column_config={"abnormal_return": st.column_config.NumberColumn(format="%.4f"),
                                "predicted_p": st.column_config.NumberColumn(format="%.3f")})


def backtest_charts(view: pd.DataFrame, col: str):
    """Calibration curve and score histogram for the filtered backtest calls."""
    bins = pd.qcut(view[col], 10, duplicates="drop")
    cal = view.groupby(bins, observed=True).agg(pred=(col, "mean"), actual=("label_binary", "mean"),
                                                n=(col, "size")).reset_index(drop=True)
    st.caption("Calibration: raw scores are over-dispersed (the model is overconfident), "
               "so the Analyze page applies Platt scaling fitted on these out-of-fold scores.")
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"], mode="markers+lines",
                                 marker=dict(size=9, color=TEAL), name="model"))
        lim = [min(cal["pred"].min(), cal["actual"].min()) - 0.02,
               max(cal["pred"].max(), cal["actual"].max()) + 0.02]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color=GREY),
                                 name="perfect calibration"))
        fig.update_layout(height=340, title="Calibration", xaxis_title="Predicted probability",
                          yaxis_title="Share that beat the S&P 500", margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.histogram(view, x=col, color=view["label_binary"].map({1: "beat", 0: "lagged"}),
                           nbins=40, barmode="overlay", opacity=0.6,
                           color_discrete_map={"beat": TEAL, "lagged": RED},
                           labels={col: "Predicted probability", "color": "Actual"})
        fig.update_layout(height=340, title="Predictions by actual outcome",
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)


def page_agent():
    st.title("How it works")
    st.markdown(f"Full stage-by-stage explanation: **[project handbook]({HANDBOOK_URL})**")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor=transparent;
        node [shape=box, style="rounded,filled", fillcolor="#3b4a5a", fontcolor=white];
        edge [color=gray];
        data [label="1. Collect\ntranscripts, prices,\nfinancials"];
        clean [label="2. Clean +\nsplit speakers"];
        align [label="3. Align with\nfinancials + returns"];
        feats [label="4. Features\nFinBERT, word lists,\nfinancial ratios"];
        evalu [label="5. Walk-forward\nevaluation"];
        agent [label="6. LangGraph agent\npicks + trains model"];
        app [label="7. This app\nscores new calls"];
        data -> clean -> align -> feats -> evalu -> agent -> app; }""")
    st.subheader("The LangGraph agent (step 6)")
    st.caption("A deterministic state machine (no LLM): quality gates on the data and features, "
               "then walks a pre-declared model ladder until a candidate passes the gate.")
    run = json.loads(RUN_PATH.read_text()) if RUN_PATH.exists() else None
    visited = set(run["node_path"]) if run else set()

    def node(n):
        fill = TEAL if n in visited else "#3b4a5a"
        return f'{n} [style="rounded,filled", fillcolor="{fill}", fontcolor="white", shape=box];'

    nodes = ["check_data", "rebuild_dataset", "check_features", "evaluate_candidate",
             "next_candidate", "train_final", "report"]
    st.graphviz_chart("digraph { rankdir=LR; bgcolor=transparent; "
                      "edge [color=gray, fontcolor=gray];"
                      + "".join(node(n) for n in nodes) + """
        check_data -> check_features [label="ok"];
        check_data -> rebuild_dataset [label="missing / too small"];
        rebuild_dataset -> check_data;
        check_data -> report [label="integrity / leakage fail"];
        check_features -> evaluate_candidate;
        evaluate_candidate -> train_final [label="pass / ladder exhausted"];
        evaluate_candidate -> next_candidate [label="fail gate"];
        next_candidate -> evaluate_candidate;
        train_final -> report; }""")
    st.caption("Teal = nodes visited in the latest run.")
    if not run:
        st.info("No run yet. `python ecrie.py agent`")
        return
    c = st.columns(3)
    c[0].metric("Status", run["status"])
    c[1].metric("Selected model", run.get("selected_config") or "—")
    c[2].metric("Checkpoints", run["checkpoints"])
    st.write("**Path taken:** " + " → ".join(run["node_path"]))
    log = pd.DataFrame([{"node": e["node"], "decision": e["decision"],
                         "details": ", ".join(f"{k}={v}" for k, v in e["details"].items())}
                        for e in run["log"]])
    st.dataframe(log, use_container_width=True, hide_index=True)


PAGES = {"🔎 Try it": page_analyze, "📊 Results": page_overview,
         "📈 Backtest": page_backtest, "⚙️ How it works": page_agent}
with st.sidebar:
    st.markdown("### 📈 ECRIE")
    st.caption("Earnings Call & Risk Intelligence Engine: does the language of an earnings "
               "call predict the stock's next 3 days versus the S&P 500?")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.markdown(f"[Source code]({REPO_URL}) · [Handbook]({HANDBOOK_URL})")
    st.caption("Research demo, not investment advice.")
PAGES[page]()
