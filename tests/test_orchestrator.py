import numpy as np
import pytest

from src.agentic.orchestrator import Orchestrator, run_orchestrator
from src.models.pipeline import CANDIDATE_LADDER, CONFIGS


def _metrics(auc, ci_low):
    return {"auc": auc, "ci_low": ci_low, "ci_high": auc + 0.02,
            "mean_fold_auc": auc, "std_fold_auc": 0.01}


def _never_rebuild():
    raise AssertionError("tests must never run the real dataset rebuild")


def make_orch(toy_df, tmp_path, scores, **kw):
    dataset = tmp_path / "final_dataset.csv"
    if kw.pop("dataset_exists", True):
        dataset.write_text("x")
    trained = []
    orch = Orchestrator(
        dataset_loader=lambda: toy_df,
        evaluator=lambda df, name: _metrics(*scores[name]),
        trainer=lambda name, df: trained.append(name) or {"config": name, "rows": len(df)},
        dataset_path=dataset,
        raw_transcripts=tmp_path / "missing.json",
        rebuilder=kw.pop("rebuilder", _never_rebuild),
        **kw,
    )
    return orch, trained


@pytest.fixture
def big_toy(toy_df):
    import pandas as pd

    return pd.concat([toy_df] * 4, ignore_index=True)  # clears MIN_DATASET_ROWS


def test_falls_back_down_the_ladder_until_gate_passes(big_toy, tmp_path):
    scores = {CANDIDATE_LADDER[0]: (0.515, 0.49), CANDIDATE_LADDER[1]: (0.53, 0.51)}
    orch, trained = make_orch(big_toy, tmp_path, scores)
    run = run_orchestrator(orch, save=False)
    assert run["status"] == "success"
    assert run["selected_config"] == CANDIDATE_LADDER[1] == trained[0]
    assert run["node_path"] == ["check_data", "check_features", "evaluate_candidate",
                                "next_candidate", "evaluate_candidate", "train_final", "report"]
    assert run["checkpoints"] > len(run["node_path"])  # MemorySaver recorded every step


def test_degraded_when_no_candidate_passes(big_toy, tmp_path):
    scores = {name: (0.50 + 0.005 * i, 0.48) for i, name in enumerate(CANDIDATE_LADDER)}
    orch, trained = make_orch(big_toy, tmp_path, scores)
    run = run_orchestrator(orch, save=False)
    assert run["status"] == "degraded"
    assert run["node_path"].count("evaluate_candidate") == len(CANDIDATE_LADDER)
    assert trained == [CANDIDATE_LADDER[-1]]  # highest AUC among the failures


def test_missing_data_without_raw_transcripts_fails_cleanly(big_toy, tmp_path):
    orch, trained = make_orch(big_toy, tmp_path, {}, dataset_exists=False)
    run = run_orchestrator(orch, save=False)
    assert run["status"] == "failed"
    assert run["node_path"] == ["check_data", "report"]
    assert trained == []


def test_missing_data_triggers_rebuild_then_continues(big_toy, tmp_path):
    raw = tmp_path / "transcripts_full.json"
    raw.write_text("[]")
    dataset = tmp_path / "final_dataset.csv"
    scores = {CANDIDATE_LADDER[0]: (0.56, 0.53)}
    orch = Orchestrator(
        dataset_loader=lambda: big_toy,
        evaluator=lambda df, name: _metrics(*scores[name]),
        trainer=lambda name, df: {"config": name, "rows": len(df)},
        rebuilder=lambda: dataset.write_text("x") or True,
        dataset_path=dataset, raw_transcripts=raw,
    )
    run = run_orchestrator(orch, save=False)
    assert run["status"] == "success"
    assert run["node_path"][:3] == ["check_data", "rebuild_dataset", "check_data"]
    assert run["rebuild_attempts"] == 1


def test_unusable_embeddings_remove_embedding_models(big_toy, tmp_path):
    emb_cols = [c for c in big_toy.columns if c.startswith("embedding_")]
    big_toy[emb_cols] = 0.0  # FinBERT "failed" for every call
    scores = {name: (0.56, 0.53) for name in CANDIDATE_LADDER}
    orch, trained = make_orch(big_toy, tmp_path, scores)
    run = run_orchestrator(orch, save=False)
    assert run["use_embeddings"] is False
    assert all(not CONFIGS[c].uses_embeddings for c in run["ladder"])
    assert not CONFIGS[trained[0]].uses_embeddings


def test_leakage_is_a_hard_failure_not_a_rebuild(big_toy, tmp_path):
    big_toy["market_date_after"] = big_toy["transcript_date"]  # return window before the call
    raw = tmp_path / "raw.json"
    raw.write_text("[]")
    orch, _ = make_orch(big_toy, tmp_path, {})
    orch.raw_transcripts = raw
    run = run_orchestrator(orch, save=False)
    assert run["status"] == "failed" and "rebuild_dataset" not in run["node_path"]


def test_crashed_node_resumes_from_checkpoint(big_toy, tmp_path):
    calls = {"n": 0}

    def flaky(df, name):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient failure")
        return _metrics(0.56, 0.53)

    orch, trained = make_orch(big_toy, tmp_path, {})
    orch._evaluate = flaky
    run = run_orchestrator(orch, save=False)
    assert run["status"] == "success" and run["resumes"] == 1
    # check_data / check_features ran once: the resume did not restart the graph
    assert run["node_path"].count("check_data") == 1
