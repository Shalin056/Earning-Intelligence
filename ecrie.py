"""
ECRIE command-line entry point.

    python ecrie.py list                     # every stage, grouped
    python ecrie.py evaluate                 # walk-forward CV report
    python ecrie.py agent                    # LangGraph run: gates -> select -> train
    python ecrie.py preprocess features      # run whole groups in order
    python ecrie.py download-transcripts --limit 50
    python ecrie.py app                      # Streamlit dashboard
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys

from config import LOG_FORMAT, LOG_LEVEL, LOGS_DIR  # importing config also sets a UTF-8 console
from src.pipeline.stages import GROUPS, STAGES, run_many, run_stage


def setup_logging() -> None:
    """Log to the console and to logs/pipeline.log."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT, handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "pipeline.log", encoding="utf-8"),
    ])
    for noisy in ("httpx", "urllib3", "yfinance", "filelock", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _list() -> None:
    current = None
    for name, (_, group, help_) in STAGES.items():
        if group != current:
            current = group
            members = f"  (run all: python ecrie.py {group})" if group in GROUPS else ""
            print(f"\n{group.upper()}{members}")
        print(f"  {name:24s} {help_}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Earnings Call & Risk Intelligence Engine")
    parser.add_argument("targets", nargs="+",
                        help="'list', 'app', a stage name, or a group "
                             f"({', '.join(GROUPS)}); several run in order")
    parser.add_argument("--limit", type=int, default=None,
                        help="download-transcripts only: cap the number of calls")
    args = parser.parse_args(argv)
    setup_logging()

    if args.targets == ["list"]:
        _list()
        return 0
    if args.targets == ["app"]:
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"])

    for target in args.targets:
        if target in GROUPS:
            ok = run_many(GROUPS[target])
        elif target in STAGES:
            kwargs = {"limit": args.limit} if target == "download-transcripts" else {}
            ok = run_stage(target, **kwargs)
        else:
            parser.error(f"unknown target {target!r}; try: python ecrie.py list")
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
