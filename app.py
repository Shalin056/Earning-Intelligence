"""
ECRIE dashboard. Every number here comes from the trained model bundle and the
walk-forward evaluation outputs; nothing is simulated.

    python ecrie.py app        (or: streamlit run app.py)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DATA_DIR, EVALUATION_DIR, MODEL_BUNDLE_PATH, RESULTS_DIR

st.set_page_config(page_title="ECRIE — Earnings Call Intelligence", page_icon="📈", layout="wide")

TEAL, RED, GREY = "#2a9d8f", "#c0392b", "#8aa1b4"
EXAMPLES_DIR = DATA_DIR / "examples"
RUN_PATH = RESULTS_DIR / "orchestration" / "latest_run.json"


# ── Loaders ────────────────────────────────────────────────────────────
@st.cache_data
def load_eval() -> dict | None:
    p = EVALUATION_DIR / "cv_results.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_oof() -> pd.DataFrame | None:
    p = EVALUATION_DIR / "oof_predictions.csv"
    return pd.read_csv(p, parse_dates=["transcript_date"]) if p.exists() else None


@st.cache_resource(show_spinner="Loading model…")
def load_predictor():
    from src.inference.predictor import EarningsCallPredictor

    return EarningsCallPredictor(MODEL_BUNDLE_PATH) if MODEL_BUNDLE_PATH.exists() else None


@st.cache_resource(show_spinner="Loading FinBERT (first run downloads ~440 MB)…")
def load_featurizer():
    from src.inference.predictor import TranscriptFeaturizer

    f = TranscriptFeaturizer()
    _ = f.encoder  # force the model load inside this cached call
    return f


def examples() -> dict[str, dict]:
    if not EXAMPLES_DIR.exists():
        return {}
    out = {}
    for p in sorted(EXAMPLES_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[f"{d['ticker']} · {d['quarter']} ({d.get('date', '')})"] = d
    return out


evaluation, oof, predictor = load_eval(), load_oof(), load_predictor()
selected = evaluation["production_config"] if evaluation else None


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def decile_text(dec: dict) -> str:
    if not dec:
        return ""
    spread, p = dec["top_minus_bottom"] * 100, dec["p_value"]
    if p < 0.05 and spread > 0:
        return (f"- **A modest economic spread.** Calls in the model's most bullish decile beat "
                f"the most bearish decile by **{spread:+.2f} pp** of 3-day abnormal return "
                f"(Welch p = {p:.3f}). It's gross of trading costs, the middle deciles aren't "
                "monotonic, and it's one test among several, so treat it as suggestive, "
                "not as a strategy.")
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
    for col, (label, value, note) in zip(st.columns(4), cards):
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
    spread = max(aucs.values()) - min(v for k, v in aucs.items() if k != "financial_xgb")
    complexity = (
        f"- **Model choice barely matters.** Best logistic regression {lr:.3f} vs best XGBoost "
        f"{xg:.3f}; every reasonable config lands within {spread:.3f} AUC of the others, with "
        "overlapping confidence intervals. With this little signal, the features set the ceiling, "
        "not the learner.")
    st.markdown(f"""
- **The signal is real but small.** The selected model (`{selected}`) scores AUC
  **{cfg['auc']:.3f}** on {evaluation['cv']['oof_rows']:,} calls it never trained on; the
  95% CI excludes a coin flip ({fmt_p(cfg['p_value_vs_random'])}). That's consistent with
  how efficient markets are around earnings: there's very little left to predict.
- **Call language holds about as much signal as reported financials.** Text-only AUC
  {best_text.get('auc', float('nan')):.3f} vs financial-only {best_fin.get('auc', float('nan')):.3f};
  the difference isn't statistically significant (see the evaluation report).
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
    st.title("Analyze an earnings call")
    if predictor is None:
        st.error("No trained model found. Run `python ecrie.py agent` (or `train`).")
        return
    st.caption(f"Model `{predictor.bundle['config']}` · trained on "
               f"{predictor.bundle['training']['rows']:,} calls. A weak statistical signal, "
               "not investment advice.")

    ex = examples()
    source = st.radio("Transcript", ["Paste text"] + (["Example from local data"] if ex else []),
                      horizontal=True)
    if source == "Paste text":
        text = st.text_area("Transcript text", height=260,
                            placeholder="Paste a full earnings call transcript…")
        ticker = st.selectbox("Ticker (for its latest financials)",
                              ["(none)"] + predictor.known_tickers)
        ticker = "" if ticker == "(none)" else ticker
    else:
        choice = st.selectbox("Call", list(ex))
        text, ticker = ex[choice]["full_text"], ex[choice]["ticker"]
        with st.expander("Show transcript"):
            st.text(text[:6000] + ("…" if len(text) > 6000 else ""))

    if not st.button("Run model", type="primary", disabled=not text.strip()):
        return
    predictor._featurizer = load_featurizer()
    with st.spinner("Cleaning → segmenting speakers → FinBERT → scoring…"):
        try:
            pred = predictor.predict_text(text, ticker)
        except ValueError as e:
            st.error(str(e))
            return

    c = st.columns(3)
    if pred.percentile is not None:
        c[0].metric("Rank vs historical calls", f"{pred.percentile:.0f}th percentile")
    c[1].metric("Calibrated P(beats S&P 500, 3 days)", f"{pred.probability:.1%}")
    c[2].metric("Latest financials used", pred.financials_as_of or "none (imputed)")
    rank = pred.percentile if pred.percentile is not None else 50
    tilt = ("among the more bullish" if rank >= 80 else "among the more bearish" if rank <= 20
            else "in the unremarkable middle of")
    ref = predictor.bundle.get("oof_reference")
    n_ref = 0 if ref is None else len(ref)
    st.info(f"This call scores {tilt} the {n_ref:,} "
            "historical calls the model was tested on. Honest scale: after calibration the "
            f"probability barely moves from 50%, because held-out AUC is only "
            f"≈ {(predictor.bundle.get('cv_metrics') or {}).get('pooled', {}).get('auc', 0.52):.2f}. "
            "The ranking carries the information; the edge is small.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("What drove this score")
        top = pred.contributions.head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["contribution"], y=top["feature"], orientation="h",
                               marker_color=[TEAL if v > 0 else RED for v in top["contribution"]]))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Contribution to the raw score's log-odds (+ = bullish)")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Language signals")
        tones = {"Management": pred.diagnostics["finbert"],
                 "Analysts": pred.diagnostics.get("finbert_analyst")}
        rows = [{"speaker": who, "tone": k, "share": v}
                for who, t in tones.items() if t for k, v in t.items()]
        fig_t = px.bar(pd.DataFrame(rows), x="share", y="speaker", color="tone", orientation="h",
                       color_discrete_map={"positive": TEAL, "negative": RED, "neutral": GREY},
                       category_orders={"tone": ["positive", "neutral", "negative"]})
        fig_t.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%",
                            legend=dict(orientation="h", y=-0.35), xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig_t, use_container_width=True)
        st.caption("FinBERT tone of management's and analysts' speech (legal disclaimers removed; "
                   "one ~510-token window each).")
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
        fig.update_layout(height=340, title="Predictions by actual outcome", margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    show = view[["ticker", "quarter", "transcript_date", col, "abnormal_return", "label_binary"]].copy()
    show["transcript_date"] = show["transcript_date"].dt.date
    show = show.rename(columns={col: "predicted_p", "label_binary": "beat_sp500"})
    st.dataframe(show.sort_values("transcript_date", ascending=False), use_container_width=True,
                 height=360, hide_index=True,
                 column_config={"abnormal_return": st.column_config.NumberColumn(format="%.4f"),
                                "predicted_p": st.column_config.NumberColumn(format="%.3f")})


def page_agent():
    st.title("LangGraph pipeline agent")
    st.caption("A deterministic state machine (no LLM): quality gates on the data and features, "
               "then walks a pre-declared model ladder until a candidate passes the gate.")
    run = json.loads(RUN_PATH.read_text()) if RUN_PATH.exists() else None
    visited = set(run["node_path"]) if run else set()

    def node(n):
        fill = TEAL if n in visited else "#3b4a5a"
        return f'{n} [style="rounded,filled", fillcolor="{fill}", fontcolor="white", shape=box];'

    nodes = ["check_data", "rebuild_dataset", "check_features", "evaluate_candidate",
             "next_candidate", "train_final", "report"]
    st.graphviz_chart("digraph { rankdir=LR; bgcolor=transparent; edge [color=gray, fontcolor=gray];"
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


PAGES = {"Overview": page_overview, "Analyze a call": page_analyze,
         "Backtest explorer": page_backtest, "Pipeline agent": page_agent}
with st.sidebar:
    st.markdown("### 📈 ECRIE")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Walk-forward evaluated · real FinBERT inference · LangGraph orchestration")
PAGES[page]()
