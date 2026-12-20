"""
Honest evaluation: walk-forward (expanding-window) cross-validation by date.

Why this replaces the old single 70/30 split as the headline number:
  * One 30% test window gives one noisy AUC. Five consecutive test windows give
    a mean, a spread, and ~2,900 out-of-fold predictions to bootstrap a CI from.
  * Folds are cut on *dates*, never shuffled, so the model only ever trains on
    calls that happened before the calls it is tested on.
  * An embargo drops training rows whose 3-day return window overlaps the test
    period, so no return information can leak across the fold boundary.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from config import CV_FOLDS, EVALUATION_DIR, FINAL_DATA_DIR, TEST_SIZE
from src.evaluation.stats import bootstrap_auc, delong_test
from src.models.pipeline import (
    BASELINE_CONFIG,
    CANDIDATE_LADDER,
    CONFIGS,
    TARGET,
    build_pipeline,
    feature_groups,
    select_config,
)

log = logging.getLogger(__name__)


# ── Data ───────────────────────────────────────────────────────────────
def load_dataset(path=None) -> pd.DataFrame:
    path = path or FINAL_DATA_DIR / "final_dataset.csv"
    df = pd.read_csv(path, low_memory=False)
    df["transcript_date"] = pd.to_datetime(df["transcript_date"])
    df["market_date_after"] = pd.to_datetime(df["market_date_after"])
    df = df.dropna(subset=[TARGET]).sort_values(["transcript_date", "ticker"])
    return df.reset_index(drop=True)


def constant_columns(df: pd.DataFrame) -> list[str]:
    num = df.select_dtypes("number")
    return [c for c in num.columns if num[c].nunique(dropna=True) <= 1]


def dataset_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    return feature_groups(df.columns, constant_cols=constant_columns(df))


# ── Folds ──────────────────────────────────────────────────────────────
def _date_blocks(dates: pd.Series, n_blocks: int) -> np.ndarray:
    """Assign each row to one of n_blocks contiguous date blocks (same date -> same block)."""
    unique = np.sort(dates.unique())
    edges = np.array_split(unique, n_blocks)
    block_of_date = {d: b for b, chunk in enumerate(edges) for d in chunk}
    return dates.map(block_of_date).to_numpy()


def _embargo(df, train_idx, test_start) -> np.ndarray:
    """Drop training rows whose return window ends on/after the test period starts."""
    keep = df.loc[train_idx, "market_date_after"] < test_start
    return np.asarray(train_idx)[keep.to_numpy()]


def walk_forward_folds(df: pd.DataFrame, n_folds: int = CV_FOLDS):
    n_dates = df["transcript_date"].nunique()
    if n_dates < n_folds + 1:
        raise ValueError(
            f"Walk-forward CV needs at least {n_folds + 1} distinct call dates, got {n_dates}.")
    blocks = _date_blocks(df["transcript_date"], n_folds + 1)
    folds = []
    for k in range(1, n_folds + 1):
        test_idx = np.where(blocks == k)[0]
        train_idx = np.where(blocks < k)[0]
        test_start = df.loc[test_idx, "transcript_date"].min()
        train_idx = _embargo(df, train_idx, test_start)
        # A fold the model can't learn from (no rows, or one outcome) is a data problem: say so.
        if len(train_idx) == 0 or df.loc[train_idx, TARGET].nunique() < 2:
            raise ValueError(
                f"Fold {k}: the training window has too few calls or only one outcome.")
        folds.append((train_idx, test_idx))
    return folds


def holdout_split(df: pd.DataFrame, test_size: float = TEST_SIZE):
    """The original project's chronological 70/30 split, with an embargo added."""
    cut_date = df["transcript_date"].quantile(1 - test_size, interpolation="nearest")
    test_idx = np.where(df["transcript_date"] >= cut_date)[0]
    train_idx = np.where(df["transcript_date"] < cut_date)[0]
    return _embargo(df, train_idx, cut_date), test_idx


# ── Evaluation ─────────────────────────────────────────────────────────
def fit_predict(df, groups, config, train_idx, test_idx) -> np.ndarray:
    y = df[TARGET].to_numpy()
    pipe = build_pipeline(config, groups, y[train_idx])
    pipe.fit(df.iloc[train_idx], y[train_idx])
    return pipe.predict_proba(df.iloc[test_idx])[:, 1]


def evaluate_config(df, groups, config, folds, n_boot: int = 2000) -> dict:
    y = df[TARGET].to_numpy()
    oof = np.full(len(df), np.nan)
    fold_aucs = []
    for train_idx, test_idx in folds:
        p = fit_predict(df, groups, config, train_idx, test_idx)
        oof[test_idx] = p
        fold_aucs.append(float(roc_auc_score(y[test_idx], p)))
    mask = ~np.isnan(oof)
    pooled = bootstrap_auc(y[mask], oof[mask], n_boot=n_boot)
    return {
        "config": config.name,
        "groups": list(config.groups),
        "learner": config.learner,
        "pca_components": config.pca_components,
        "fold_aucs": fold_aucs,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "std_fold_auc": float(np.std(fold_aucs)),
        "pooled": pooled,
        "oof": oof,
    }


def decile_returns(df, oof, n_bins: int = 10) -> dict:
    """Economic check: realised abnormal return by predicted-probability decile."""
    mask = ~np.isnan(oof)
    sub = pd.DataFrame({"p": oof[mask], "ret": df.loc[mask, "abnormal_return"].to_numpy()})
    sub["decile"] = pd.qcut(sub["p"].rank(method="first"), n_bins, labels=False) + 1
    table = sub.groupby("decile")["ret"].agg(["mean", "count"]).reset_index()
    top = sub.loc[sub.decile == n_bins, "ret"]
    bottom = sub.loc[sub.decile == 1, "ret"]
    t = sps.ttest_ind(top, bottom, equal_var=False)
    return {
        "by_decile": table.to_dict("records"),
        "top_minus_bottom": float(top.mean() - bottom.mean()),
        "t_stat": float(t.statistic),
        "p_value": float(t.pvalue),
    }


def run_evaluation(config_names=None, n_boot: int = 2000, save: bool = True, df=None) -> dict:
    df = load_dataset() if df is None else df
    groups = dataset_groups(df)
    folds = walk_forward_folds(df)
    names = config_names or list(CONFIGS)

    log.info("Dataset: %s calls, %d tickers, %s -> %s", f"{len(df):,}", df.ticker.nunique(),
             df.transcript_date.min().date(), df.transcript_date.max().date())
    log.info("Features: financial=%d, text=%d, embedding=%d",
             len(groups["financial"]), len(groups["text"]), len(groups["embedding"]))
    log.info("Walk-forward folds (train/test sizes): %s", [(len(a), len(b)) for a, b in folds])

    results = {}
    for name in names:
        r = evaluate_config(df, groups, CONFIGS[name], folds, n_boot=n_boot)
        results[name] = r
        pl = r["pooled"]
        log.info("%-18s fold-mean AUC %.3f ± %.3f | pooled %.3f [%.3f, %.3f]", name,
                 r["mean_fold_auc"], r["std_fold_auc"], pl["auc"], pl["ci_low"], pl["ci_high"])

    y = df[TARGET].to_numpy()
    mask = ~np.isnan(next(iter(results.values()))["oof"])
    selected, gate_passed = select_config(results)
    log.info("Selected model (first on the ladder to pass the gate): %s%s", selected,
             "" if gate_passed else "  [NO config passed the gate]")

    # Does each config beat the financial-only baseline? (paired DeLong)
    comparisons = {}
    if BASELINE_CONFIG in results:
        for other in results:
            if other != BASELINE_CONFIG:
                comparisons[f"{other}_vs_{BASELINE_CONFIG}"] = delong_test(
                    y[mask], results[other]["oof"][mask], results[BASELINE_CONFIG]["oof"][mask])

    holdout = {}
    tr, te = holdout_split(df)
    for name in {selected, BASELINE_CONFIG} & set(names):
        p = fit_predict(df, groups, CONFIGS[name], tr, te)
        holdout[name] = bootstrap_auc(y[te], p, n_boot=n_boot)
    holdout_info = {"train_rows": len(tr), "test_rows": len(te),
                    "test_start": str(df.loc[te, "transcript_date"].min().date())}

    deciles = decile_returns(df, results[selected]["oof"])

    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "rows": len(df), "tickers": int(df.ticker.nunique()),
            "date_min": str(df.transcript_date.min().date()),
            "date_max": str(df.transcript_date.max().date()),
            "positive_rate": float(df[TARGET].mean()),
            "n_features": {k: len(v) for k, v in groups.items()},
        },
        "cv": {"n_folds": len(folds), "oof_rows": int(mask.sum()),
               "fold_sizes": [[len(a), len(b)] for a, b in folds]},
        "configs": {k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in results.items()},
        "comparisons": comparisons,
        "holdout_70_30": {"info": holdout_info, "results": holdout},
        "deciles": deciles,
        "production_config": selected,
        "gate_passed": gate_passed,
        "baseline_config": BASELINE_CONFIG,
    }
    if save:
        save_outputs(df, results, summary)
    return summary


# ── Outputs ────────────────────────────────────────────────────────────
def save_outputs(df, results, summary) -> None:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVALUATION_DIR / "cv_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    rows = []
    for name, r in summary["configs"].items():
        rows.append({"config": name, "learner": r["learner"], "groups": "+".join(r["groups"]),
                     "mean_fold_auc": round(r["mean_fold_auc"], 4),
                     "std_fold_auc": round(r["std_fold_auc"], 4),
                     "pooled_auc": round(r["pooled"]["auc"], 4),
                     "ci_low": round(r["pooled"]["ci_low"], 4),
                     "ci_high": round(r["pooled"]["ci_high"], 4),
                     "p_vs_random": round(r["pooled"]["p_value_vs_random"], 4)})
    pd.DataFrame(rows).to_csv(EVALUATION_DIR / "cv_summary.csv", index=False)

    mask = ~np.isnan(next(iter(results.values()))["oof"])
    oof = df.loc[mask, ["ticker", "quarter", "transcript_date", "abnormal_return", TARGET]].copy()
    oof["transcript_date"] = oof["transcript_date"].dt.date
    for name, r in results.items():
        oof[f"p_{name}"] = np.round(r["oof"][mask], 5)
    oof.to_csv(EVALUATION_DIR / "oof_predictions.csv", index=False)

    _plots(summary)
    (EVALUATION_DIR / "REPORT.md").write_text(render_report(summary), encoding="utf-8")
    log.info("Saved evaluation outputs to %s", EVALUATION_DIR)


def _plots(summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = summary["configs"]
    names = sorted(cfg, key=lambda k: cfg[k]["pooled"]["auc"])
    auc = [cfg[k]["pooled"]["auc"] for k in names]
    lo = [cfg[k]["pooled"]["auc"] - cfg[k]["pooled"]["ci_low"] for k in names]
    hi = [cfg[k]["pooled"]["ci_high"] - cfg[k]["pooled"]["auc"] for k in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2a9d8f" if k == summary["production_config"] else "#8aa1b4" for k in names]
    ax.barh(names, auc, xerr=[lo, hi], color=colors, capsize=3)
    ax.axvline(0.5, color="#c0392b", ls="--", lw=1, label="random (0.5)")
    ax.set_xlim(0.45, max(0.6, max(a + h for a, h in zip(auc, hi, strict=True)) + 0.01))
    ax.set_xlabel("Pooled out-of-fold ROC-AUC (95% bootstrap CI)")
    ax.set_title("Walk-forward CV: predicting 3-day abnormal-return direction")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(EVALUATION_DIR / "auc_by_config.png", dpi=140)
    plt.close(fig)

    if summary["deciles"]:
        d = pd.DataFrame(summary["deciles"]["by_decile"])
        fig, ax = plt.subplots(figsize=(7, 3.8))
        colors = ["#c0392b" if v < 0 else "#2a9d8f" for v in d["mean"]]
        ax.bar(d["decile"], d["mean"] * 100, color=colors)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Predicted-probability decile (1 = most bearish, 10 = most bullish)")
        ax.set_ylabel("Mean 3-day abnormal return (%)")
        ax.set_title(f"Out-of-fold deciles ({summary['production_config']})")
        ax.set_xticks(d["decile"])
        fig.tight_layout()
        fig.savefig(EVALUATION_DIR / "decile_returns.png", dpi=140)
        plt.close(fig)


def render_report(s) -> str:
    d = s["dataset"]
    lines = [
        "# ECRIE evaluation report",
        "",
        f"_Generated {s['generated']} by `python ecrie.py evaluate`._",
        "",
        f"**Data:** {d['rows']:,} earnings calls, {d['tickers']} S&P 500 tickers, "
        f"{d['date_min']} → {d['date_max']}. Positive class (abnormal return > 0): "
        f"{d['positive_rate']:.1%}.",
        f"**Features:** {d['n_features']['financial']} financial, {d['n_features']['text']} "
        f"text/sentiment, {d['n_features']['embedding']} FinBERT embedding dims.",
        f"**Protocol:** {s['cv']['n_folds']}-fold walk-forward CV by date with an embargo; "
        f"{s['cv']['oof_rows']:,} out-of-fold predictions. 95% CIs from 2,000 bootstrap resamples.",
        "",
        "## Walk-forward cross-validation",
        "",
        "| Config | Learner | Fold-mean AUC | Pooled AUC [95% CI] | p (AUC ≤ 0.5) |",
        "|---|---|---|---|---|",
    ]
    for name, r in sorted(s["configs"].items(), key=lambda kv: -kv[1]["pooled"]["auc"]):
        pl = r["pooled"]
        star = " **(selected)**" if name == s["production_config"] else ""
        lines.append(f"| `{name}`{star} | {r['learner']} | {r['mean_fold_auc']:.3f} ± "
                     f"{r['std_fold_auc']:.3f} | {pl['auc']:.3f} [{pl['ci_low']:.3f}, "
                     f"{pl['ci_high']:.3f}] | {pl['p_value_vs_random']:.3f} |")
    lines += ["", f"Model selection: first config on the pre-declared ladder "
              f"`{' → '.join(CANDIDATE_LADDER)}` "
              f"whose pooled AUC ≥ threshold and whose 95% CI excludes 0.5 → "
              f"**`{s['production_config']}`**"
              f"{'' if s['gate_passed'] else ' (no config passed; best AUC shown)'}.",
              "", "## Does it beat the financial-only baseline? (paired DeLong, pooled OOF)", "",
              f"Each row compares a config against `{s['baseline_config']}`.", "",
              "| Config | ΔAUC vs baseline | p-value |", "|---|---|---|"]
    for name, c in s["comparisons"].items():
        lines.append(f"| `{name.split('_vs_')[0]}` | {c['delta']:+.3f} | {c['p_value']:.3f} |")
    h = s["holdout_70_30"]
    lines += ["", "## Single chronological 70/30 hold-out (the original project's protocol)", "",
              f"Train {h['info']['train_rows']:,} rows (after embargo), "
              f"test {h['info']['test_rows']:,} "
              f"rows from {h['info']['test_start']}.", "",
              "| Config | AUC [95% CI] |", "|---|---|"]
    for name, r in h["results"].items():
        lines.append(f"| `{name}` | {r['auc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] |")
    if s["deciles"]:
        dd = s["deciles"]
        lines += ["", "## Economic check: returns by predicted decile", "",
                  f"Top-decile minus bottom-decile mean 3-day abnormal return: "
                  f"**{dd['top_minus_bottom'] * 100:+.2f} pp** (Welch t = {dd['t_stat']:.2f}, "
                  f"p = {dd['p_value']:.3f}).", "",
                  "![AUC by config](auc_by_config.png)", "",
                  "![Decile returns](decile_returns.png)"]
    return "\n".join(lines) + "\n"
