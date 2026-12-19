"""
Download real S&P 500 earnings-call transcripts from Hugging Face and write
data/raw/transcripts/transcripts_full.json in the schema TranscriptCleaner expects.

Source: https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts
(The transcripts themselves are third-party content: they are never committed.)

This replaces the old two-step flow (download to .txt files, then a "bridge"
script to JSON) and the synthetic-transcript generator, which is gone entirely.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path

from config import RAW_DATA_DIR, TRANSCRIPT_DATASET

log = logging.getLogger(__name__)

QA_RE = re.compile(
    r"Questions?\s+and\s+Answers?|Q\s*&\s*A\s+Session|Q\s*&\s*A\b|Question\s+Session"
    r"|Question-and-Answer|Analyst\s+Questions?|Questions?\s+from\s+Analysts?",
    re.IGNORECASE,
)


def split_prepared_qa(text: str) -> tuple[str, str]:
    """Split a transcript into (prepared remarks, Q&A) at the first Q&A marker."""
    m = QA_RE.search(text)
    if m:
        return text[: m.start()].strip(), text[m.start():].strip()
    return text.strip(), ""


def render_transcript(row: dict) -> str | None:
    """Turn one dataset row into plain transcript text (speaker line, blank, text)."""
    structured = row.get("structured_content")
    if structured:
        lines: list[str] = []
        for seg in structured:
            speaker = (seg.get("speaker") or "").strip()
            text = (seg.get("text") or "").strip()
            if speaker:
                lines += [speaker, ""]
            if text:
                lines += [text, ""]
        body = "\n".join(lines).strip()
        if body:
            return body
    raw = (row.get("content") or "").strip()
    return raw or None


def row_to_record(row: dict) -> dict | None:
    """One Hugging Face row -> the transcript record the cleaner expects (None if empty)."""
    text = render_transcript(row)
    if not text:
        return None
    ticker = str(row.get("symbol", "")).strip().upper()
    quarter = int(row.get("quarter", 0) or 0)
    year = int(row.get("year", 0) or 0)
    date = str(row.get("date", "")).strip()[:10]  # 'YYYY-MM-DD HH:MM:SS' -> date
    prepared, qa = split_prepared_qa(text)
    return {
        "ticker": ticker,
        "company_name": row.get("company_name") or ticker,
        "quarter": f"Q{quarter} {year}",
        "date": date,
        "fiscal_year": year,
        "fiscal_quarter": quarter,
        "source": "REAL",
        "full_text": text,
        "prepared_remarks": prepared,
        "qa_section": qa,
        "word_count": len(text.split()),
    }


def download_transcripts(
    year_min: int = 2022,
    year_max: int = 2026,
    limit: int | None = None,
    output_file: Path | None = None,
) -> Path:
    """Download the calls from year_min to year_max, drop duplicates, save as one JSON file."""
    from datasets import load_dataset  # heavy import, only needed here

    output_file = output_file or RAW_DATA_DIR / "transcripts" / "transcripts_full.json"
    log.info("Loading '%s' from Hugging Face", TRANSCRIPT_DATASET)
    ds = load_dataset(TRANSCRIPT_DATASET, split="train")
    ds = ds.filter(lambda r: year_min <= int(r["year"]) <= year_max)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    records, seen = [], set()
    for row in ds:
        rec = row_to_record(row)
        if rec is None:
            continue
        key = (rec["ticker"], rec["quarter"])
        if key in seen:  # keep the first copy of duplicated calls
            continue
        seen.add(key)
        records.append(rec)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

    by_year = Counter(r["fiscal_year"] for r in records)
    log.info("Saved %s transcripts to %s", f"{len(records):,}", output_file)
    log.info("By fiscal year: %s", dict(sorted(by_year.items())))
    return output_file
