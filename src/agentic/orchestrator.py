"""
LangGraph orchestrator: runs the modelling pipeline as a state machine with
quality gates, real branching, a bounded retry loop and checkpointing.

    check_data ─ok─► check_features ─► evaluate_candidate ─pass─► train_final ─► report ─► END
        │   ▲                                   │      ▲  │
        │   └── rebuild_dataset ◄──rebuild──┘    retry│  │ exhausted (keep best, mark degraded)
        │                                       ▼      │  └──────────────────► train_final
        └──fail──► report                  next_candidate

What makes each decision real (vs. the course-project version, whose loop-back
edge could never fire and whose MemorySaver was never attached):
  * check_data     – row count, temporal integrity (no post-call prices before
                     the call), no leakage columns among the features. If the
                     dataset is missing/too small and raw transcripts exist, it
                     routes to rebuild_dataset and loops back (max MAX_RETRIES).
  * check_features – FinBERT embeddings must be present and non-degenerate;
                     otherwise the candidate ladder drops every embedding model.
  * evaluate_candidate / next_candidate – walk-forward CV on the current
                     candidate; if it fails the gate (AUC >= threshold and CI
                     excludes 0.5) the graph loops to the next candidate on a
                     pre-declared ladder. This loop runs in practice: on the
                     current data the XGBoost+FinBERT model fails and the agent
                     falls back to logistic regression.
  * Checkpointing  – the graph is compiled with a MemorySaver checkpointer and
                     a thread id; the full per-step state history is written to
                     the run report, and if a node raises, the run resumes from
                     the last checkpoint instead of starting over.

All decisions are deterministic rules — no LLM is involved — so runs are
reproducible and auditable.
"""

from __future__ import annotations

import json
import logging
import operator
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

import numpy as np
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from config import (
    BASELINE_ROC_AUC_THRESHOLD,
    FINAL_DATA_DIR,
    MAX_RETRIES,
    MIN_DATASET_ROWS,
    MIN_EMBEDDING_DIMS,
    RAW_DATA_DIR,
    RESULTS_DIR,
)
from src.models.pipeline import CANDIDATE_LADDER, CONFIGS, LEAK_COLUMNS, passes_gate

log = logging.getLogger(__name__)

RUNS_DIR = RESULTS_DIR / "orchestration"


class PipelineState(TypedDict, total=False):
    run_id: str
    status: str                                   # running | success | degraded | failed
    rebuild_attempts: int
    use_embeddings: bool
    ladder: list[str]
    candidate_index: int
    candidate_results: dict                       # config -> pooled metrics
    selected_config: str
    data_summary: dict
    log: Annotated[list[dict], operator.add]      # append-only decision log
    errors: Annotated[list[str], operator.add]


def _entry(node: str, decision: str, **details) -> dict:
    return {"time": datetime.now().isoformat(timespec="seconds"), "node": node,
            "decision": decision, "details": details}


class Orchestrator:
    """Nodes are methods so they can share a cached dataset (kept out of the
    checkpointed state, which must stay small and serialisable)."""

    def __init__(self, dataset_loader=None, evaluator=None, trainer=None, rebuilder=None,
                 dataset_path: Path | None = None, raw_transcripts: Path | None = None):
        from src.evaluation import walk_forward as wf

        self._load = dataset_loader or wf.load_dataset
        self._evaluate = evaluator or self._default_evaluate
        self._train = trainer or self._default_train
        self._rebuild = rebuilder or self._default_rebuild
        self.dataset_path = dataset_path or FINAL_DATA_DIR / "final_dataset.csv"
        self.raw_transcripts = (raw_transcripts
                                or RAW_DATA_DIR / "transcripts" / "transcripts_full.json")
        self._df = None
        self._folds = None

    # ── default actions (real pipeline) ───────────────────────────────
    def _default_evaluate(self, df, config_name):
        from src.evaluation import walk_forward as wf

        if self._folds is None:
            self._folds = wf.walk_forward_folds(df)
        r = wf.evaluate_config(df, wf.dataset_groups(df), CONFIGS[config_name], self._folds)
        spread = {"mean_fold_auc": r["mean_fold_auc"], "std_fold_auc": r["std_fold_auc"]}
        return r["pooled"] | spread

    @staticmethod
    def _default_train(config_name, df):
        from src.models.train_final import train_final_model

        bundle = train_final_model(config_name, df=df)
        return {"config": bundle["config"], "rows": bundle["training"]["rows"]}

    @staticmethod
    def _default_rebuild():
        from src.pipeline.stages import REBUILD_DATASET, run_many

        return run_many(REBUILD_DATASET)

    def dataset(self):
        if self._df is None:
            self._df = self._load()
        return self._df

    # ── nodes ─────────────────────────────────────────────────────────
    def check_data(self, state: PipelineState) -> dict:
        if not self.dataset_path.exists():
            return {"data_summary": {"ok": False, "fixable": True, "reason": "missing"},
                    "log": [_entry("check_data", "dataset missing", path=str(self.dataset_path))]}
        df = self.dataset()
        problems, fixable = [], True
        if len(df) < MIN_DATASET_ROWS:
            problems.append(f"only {len(df)} rows (< {MIN_DATASET_ROWS})")
        # Integrity / leakage failures are code bugs: rebuilding the data won't fix them.
        bad_time = int(((df["market_date_after"] <= df["transcript_date"])).sum())
        if bad_time:
            fixable = False
            problems.append(f"{bad_time} rows whose return window ends on/before the call")
        from src.evaluation.walk_forward import dataset_groups

        groups = dataset_groups(df)
        used = {column for columns in groups.values() for column in columns}
        leaked = sorted(used & LEAK_COLUMNS)
        if leaked:
            fixable = False
            problems.append(f"leakage columns among features: {leaked}")
        summary = {"ok": not problems, "fixable": fixable, "rows": len(df),
                   "tickers": int(df["ticker"].nunique()),
                   "date_min": str(df["transcript_date"].min().date()),
                   "date_max": str(df["transcript_date"].max().date()),
                   "reason": "; ".join(problems) or None}
        decision = "data passed quality gate" if not problems else "data failed quality gate"
        return {"data_summary": summary, "log": [_entry("check_data", decision, **summary)]}

    def route_after_data(self, state: PipelineState) -> str:
        summary = state["data_summary"]
        if summary["ok"]:
            return "ok"
        attempts_left = state.get("rebuild_attempts", 0) < MAX_RETRIES
        can_rebuild = self.raw_transcripts.exists() and attempts_left
        return "rebuild" if (can_rebuild and summary["fixable"]) else "fail"

    def rebuild_dataset(self, state: PipelineState) -> dict:
        attempt = state.get("rebuild_attempts", 0) + 1
        ok = bool(self._rebuild())
        self._df = None  # force reload on the next check
        self._folds = None
        return {"rebuild_attempts": attempt,
                "log": [_entry("rebuild_dataset", "rebuilt dataset" if ok else "rebuild failed",
                               attempt=attempt)],
                "errors": [] if ok else [f"rebuild attempt {attempt} failed"]}

    def check_features(self, state: PipelineState) -> dict:
        df = self.dataset()
        emb_cols = [c for c in df.columns if c.startswith("embedding_")]
        reasons = []
        if len(emb_cols) < MIN_EMBEDDING_DIMS:
            reasons.append(f"{len(emb_cols)} embedding dims (< {MIN_EMBEDDING_DIMS})")
        else:
            emb = df[emb_cols].to_numpy(float)
            zero_rows = float(np.mean(np.all(np.nan_to_num(emb) == 0, axis=1)))
            if zero_rows > 0.05:
                reasons.append(
                    f"{zero_rows:.1%} of calls have all-zero embeddings (FinBERT failures)")
            if np.nanstd(emb, axis=0).max() == 0:
                reasons.append("embeddings have zero variance")
        use_emb = not reasons
        ladder = [c for c in CANDIDATE_LADDER if use_emb or not CONFIGS[c].uses_embeddings]
        decision = ("embeddings usable: full candidate ladder" if use_emb
                    else "embeddings unusable: dropping embedding models from the ladder")
        return {"use_embeddings": use_emb, "ladder": ladder, "candidate_index": 0,
                "log": [_entry("check_features", decision, embedding_dims=len(emb_cols),
                               reasons=reasons, ladder=ladder)]}

    def evaluate_candidate(self, state: PipelineState) -> dict:
        name = state["ladder"][state["candidate_index"]]
        metrics = {k: float(v) for k, v in self._evaluate(self.dataset(), name).items()}
        passed = passes_gate(metrics)
        results = dict(state.get("candidate_results") or {})
        results[name] = metrics | {"passed_gate": passed}
        return {"candidate_results": results,
                "log": [_entry("evaluate_candidate",
                               f"{name} {'PASSED' if passed else 'FAILED'} gate",
                               auc=round(metrics["auc"], 4), ci_low=round(metrics["ci_low"], 4),
                               ci_high=round(metrics["ci_high"], 4),
                               threshold=BASELINE_ROC_AUC_THRESHOLD)]}

    @staticmethod
    def route_after_eval(state: PipelineState) -> str:
        name = state["ladder"][state["candidate_index"]]
        if state["candidate_results"][name]["passed_gate"]:
            return "pass"
        return "retry" if state["candidate_index"] + 1 < len(state["ladder"]) else "exhausted"

    @staticmethod
    def next_candidate(state: PipelineState) -> dict:
        i = state["candidate_index"]
        old, new = state["ladder"][i], state["ladder"][i + 1]
        return {"candidate_index": i + 1,
                "log": [_entry("next_candidate", f"falling back from {old} to {new}",
                               reason="previous candidate failed the quality gate")]}

    def train_final(self, state: PipelineState) -> dict:
        results = state["candidate_results"]
        passed = [n for n in state["ladder"] if results.get(n, {}).get("passed_gate")]
        if passed:
            chosen, status = passed[0], "success"
        else:
            chosen, status = max(results, key=lambda n: results[n]["auc"]), "degraded"
        info = self._train(chosen, self.dataset())
        return {"selected_config": chosen, "status": status,
                "log": [_entry("train_final", f"trained {chosen}",
                               status=status, **{k: v for k, v in info.items() if k != "config"})]}

    @staticmethod
    def report(state: PipelineState) -> dict:
        # Only train_final sets success/degraded; reaching here without it = failure.
        status = state.get("status")
        if status not in ("success", "degraded"):
            status = "failed"
        return {"status": status,
                "log": [_entry("report", f"run finished: {status}")]}

    # ── graph ─────────────────────────────────────────────────────────
    def build(self, checkpointer=None):
        g = StateGraph(PipelineState)
        for name in ("check_data", "rebuild_dataset", "check_features", "evaluate_candidate",
                     "next_candidate", "train_final", "report"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("check_data")
        g.add_conditional_edges("check_data", self.route_after_data,
                                {"ok": "check_features", "rebuild": "rebuild_dataset",
                                 "fail": "report"})
        g.add_edge("rebuild_dataset", "check_data")
        g.add_edge("check_features", "evaluate_candidate")
        g.add_conditional_edges("evaluate_candidate", self.route_after_eval,
                                {"pass": "train_final", "retry": "next_candidate",
                                 "exhausted": "train_final"})
        g.add_edge("next_candidate", "evaluate_candidate")
        g.add_edge("train_final", "report")
        g.add_edge("report", END)
        return g.compile(checkpointer=checkpointer or MemorySaver())


def run_orchestrator(orchestrator: Orchestrator | None = None, save: bool = True,
                     max_resumes: int = 1) -> dict:
    orch = orchestrator or Orchestrator()
    graph = orch.build()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 50}
    initial: PipelineState = {"run_id": run_id, "status": "running", "rebuild_attempts": 0,
                              "candidate_results": {}, "log": [], "errors": []}
    resumes, payload = 0, initial
    while True:
        try:
            final = graph.invoke(payload, config)
            break
        except Exception as exc:  # a node crashed: resume from the last checkpoint
            if resumes >= max_resumes:
                raise
            resumes += 1
            done = [s.next[0] for s in reversed(list(graph.get_state_history(config))) if s.next]
            log.warning("Node failed (%r); resuming from the checkpoint after %s", exc, done[-2:])
            payload = None  # None = continue this thread from its last checkpoint

    # Checkpoint history = the exact path the graph took, step by step.
    history = list(graph.get_state_history(config))
    path = [s.next[0] for s in reversed(history) if s.next and s.next[0] != "__start__"]
    out = dict(final)
    out["node_path"] = path
    out["checkpoints"] = len(history)
    out["resumes"] = resumes

    for e in out["log"]:
        log.info("[%-18s] %s", e["node"], e["decision"])
    log.info("Status: %s | selected: %s | path: %s", out["status"], out.get("selected_config"),
             " -> ".join(path))

    if save:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / "latest_run.json").write_text(json.dumps(out, indent=2, default=str))
        (RUNS_DIR / "latest_run.md").write_text(_render(out), encoding="utf-8")
    return out


def _render(run: dict) -> str:
    lines = [f"# LangGraph run `{run['run_id']}`", "",
             f"**Status:** {run['status']}  ",
             f"**Selected model:** `{run.get('selected_config')}`  ",
             f"**Path:** {' → '.join(run['node_path'])}  ",
             f"**Checkpoints recorded:** {run['checkpoints']}", "",
             "| Node | Decision | Details |", "|---|---|---|"]
    for e in run["log"]:
        details = ", ".join(f"{k}={v}" for k, v in e["details"].items())
        lines.append(f"| {e['node']} | {e['decision']} | {details} |")
    return "\n".join(lines) + "\n"
