"""
Step 2a: clean the raw transcripts.

Removes boilerplate that would bias tone measures (safe-harbor disclaimers,
greetings, operator instructions) and tidies the text, while KEEPING the line
structure ("Speaker name / blank line / speech") that speaker segmentation
relies on. The same `clean_transcript` runs at training time and in the app.

Input:  data/raw/transcripts/transcripts_full.json
Output: data/processed/transcripts/transcripts_cleaned.json (+ a metadata CSV and statistics)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime

import pandas as pd
from tqdm import tqdm

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR

log = logging.getLogger(__name__)

# Boilerplate that is uniformly formal/positive and drowns out the real tone of a call.
BOILERPLATE_PATTERNS = [
    # Safe-harbor / forward-looking-statement blocks
    r"(?si)this (?:call|conference|presentation|release|discussion)"
    r" (?:contains?|includes?|may contain) forward.{0,20}looking statements?.{0,600}(?=\n\n|\Z)",
    r"(?si)(?:caution|cautionary).{0,30}forward.{0,10}looking.{0,400}(?=\n\n|\Z)",
    r"(?si)actual results? (?:may|could|might) (?:differ|vary).{0,400}(?=\n\n|\Z)",
    r"(?si)(?:annual|quarterly) report on form \d+.{0,200}(?=\n\n|\Z)",
    # Opening greeting (only near the start of the text)
    r"(?i)^.{0,400}(?:good (?:morning|afternoon|evening)[,.]?\s+(?:everyone|ladies|and welcome)"
    r"|welcome to the .{0,60}(?:earnings|results|quarter).{0,60}(?:call|conference)"
    r"|thank you for (?:joining|standing by|participating))[^\n]{0,200}",
    # Operator instructions and sign-off
    r"(?im)^operator\s*:?.{0,200}"
    r"(?:press \*|mute|queue|questions? and answers?|Q&A session)[^\n]{0,200}$",
    r"(?i)(?:ladies and gentlemen,? )?(?:this concludes|thank you for joining"
    r"|you may (?:now )?disconnect)[^\n]{0,200}",
]

METADATA_FIELDS = ["ticker", "company_name", "quarter", "date", "fiscal_year", "fiscal_quarter",
                   "source"]
METADATA_DEFAULTS = {"fiscal_year": 0, "fiscal_quarter": 0, "source": "UNKNOWN"}


def remove_boilerplate(text: str) -> str:
    if not text or not isinstance(text, str):
        return text
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, " ", text)
    return re.sub(r"  +", " ", text).strip()


def normalize_text(text: str) -> tuple[str, int]:
    """Tidy whitespace, punctuation and artefacts. Returns (text, characters removed)."""
    if not text or not isinstance(text, str):
        return "", 0
    original_length = len(text)

    # Whitespace: keep line breaks (speaker segmentation needs them), at most one blank line.
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    text = re.sub(r"\[.*?\]", "", text)           # [pause], [music], ...
    text = re.sub(r"<[^>]+>", "", text)           # stray HTML tags
    text = re.sub(r"\.{2,}", ".", text)           # repeated punctuation
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)
    text = re.sub(r"[@#$%^&*~`]", "", text)       # symbols that carry no meaning here
    text = re.sub(r"—|–", "-", text)              # one kind of dash
    text = re.sub(r"[^\S\n]+-[^\S\n]+", " - ", text)
    text = re.sub(r"([.!?])[^\S\n]+", r"\1 ", text)
    # Filler words ("um", "you know") are kept on purpose: they can signal uncertainty.
    text = text.strip()
    return text, original_length - len(text)


def clean_transcript(record: dict) -> dict:
    """Clean one raw transcript record (prepared remarks, Q&A and full text)."""
    metadata = {field: record.get(field, METADATA_DEFAULTS.get(field, ""))
                for field in METADATA_FIELDS}
    prepared = remove_boilerplate(record.get("prepared_remarks") or "")
    qa = remove_boilerplate(record.get("qa_section") or "")
    full = remove_boilerplate(record.get("full_text") or "")

    clean_prepared, removed_prepared = normalize_text(prepared)
    clean_qa, removed_qa = normalize_text(qa)
    clean_full, _ = normalize_text(full)
    return {
        **metadata,
        "prepared_remarks_original_length": len(prepared),
        "prepared_remarks_cleaned_length": len(clean_prepared),
        "prepared_remarks_cleaned": clean_prepared,
        "qa_section_original_length": len(qa),
        "qa_section_cleaned_length": len(clean_qa),
        "qa_section_cleaned": clean_qa,
        "full_text_original_length": len(full),
        "full_text_cleaned_length": len(clean_full),
        "full_text_cleaned": clean_full,
        "total_chars_removed": removed_prepared + removed_qa,
        "cleaning_timestamp": datetime.now().isoformat(),
    }


def run() -> list[dict]:
    raw_path = RAW_DATA_DIR / "transcripts" / "transcripts_full.json"
    with open(raw_path, encoding="utf-8") as f:
        raw = json.load(f)
    raw = [record for record in raw if record.get("source", "").upper() != "SYNTHETIC"]
    log.info("Cleaning %s transcripts", f"{len(raw):,}")

    cleaned = [clean_transcript(record) for record in tqdm(raw, desc="Cleaning")]
    if not cleaned:
        raise RuntimeError(f"No transcripts to clean in {raw_path}")

    output_dir = PROCESSED_DATA_DIR / "transcripts"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "transcripts_cleaned.json", "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)
    pd.DataFrame(cleaned)[["ticker", "company_name", "quarter", "date",
                           "full_text_original_length", "full_text_cleaned_length",
                           "total_chars_removed", "cleaning_timestamp"]].to_csv(
        output_dir / "transcripts_cleaned_metadata.csv", index=False)

    original = sum(t["full_text_original_length"] for t in cleaned) / len(cleaned)
    after = sum(t["full_text_cleaned_length"] for t in cleaned) / len(cleaned)
    stats = {
        "total_processed": len(raw), "successfully_cleaned": len(cleaned), "failed": 0,
        "avg_original_length": original, "avg_cleaned_length": after,
        "total_chars_removed": sum(t["total_chars_removed"] for t in cleaned),
    }
    with open(output_dir / "cleaning_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Cleaned %s transcripts; average length %.0f -> %.0f characters",
             f"{len(cleaned):,}", original, after)
    return cleaned
