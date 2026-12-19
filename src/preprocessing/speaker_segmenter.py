"""
Step 2b: split each call into what management said and what analysts said.

Primary method: parse speaker turns. Transcripts are laid out as
"Speaker name / blank line / speech", so we know who said what. Q&A starts at
the operator's hand-over ("our first question comes from ..."); analysts are
the new speakers in Q&A who mostly ask questions. (An older keyword split cut
at the operator's intro, "a Q&A session will follow", in ~26% of calls.)

Fallback for text without that layout (e.g. a transcript pasted as one
paragraph): find the Q&A section by keywords and treat questions as analyst
speech. Used for 8 of 6,869 real calls.

Input:  data/processed/transcripts/transcripts_cleaned.json
Output: data/processed/transcripts/transcripts_segmented.json (+ metadata CSV and statistics)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import PROCESSED_DATA_DIR

log = logging.getLogger(__name__)

# ── Turn-based segmentation ────────────────────────────────────────────
OPERATOR_NAMES = {"operator", "moderator", "coordinator"}
# Header lines that look like a speaker name but aren't one.
NOT_A_SPEAKER = {
    "company participants", "conference call participants", "corporate participants",
    "participants", "presentation", "question-and-answer session",
    "questions and answers", "q&a", "executives", "analysts",
}
# The operator handing over to the first questioner.
QA_START_RE = re.compile(
    r"(?:our|the|your) (?:first|1st) question|first question (?:comes|is coming|will come|today)"
    r"|questions? (?:today )?(?:will )?(?:comes?|is coming|come) from"
    r"|(?:comes|come) from the line of"
    r"|(?:take|have) (?:the|our|your)? ?(?:first |next )?question from"
    r"|now (?:open|turn) (?:it |the (?:call|line|floor) )?(?:up )?(?:for|to) (?:your )?questions"
    r"|begin the question[- ]and[- ]answer|conducting a question[- ]and[- ]answer",
    re.IGNORECASE,
)
# An operator turn that only introduces someone: "Jane Doe from Bank X."
INTRO_ONLY_RE = re.compile(
    r"^[A-Z][\w'.-]+(?: [A-Z][\w'.-]+){0,3},? (?:from|with|of) [A-Z][^.?!]{1,60}\.?$")
# Phrases that *announce* a later Q&A rather than start it.
ANNOUNCEMENT_RE = re.compile(
    r"will (?:follow|be (?:conducted|held|a)|take place)|later|at the (?:end|conclusion)"
    r"|following (?:the|our) (?:presentation|prepared|remarks)"
    r"|after (?:the|our) (?:presentation|prepared)"
    r"|instructions will", re.IGNORECASE,
)
MIN_TURNS = 4                 # fewer turns than this: not a real call layout
MAX_QUESTION_WORDS = 300      # a first question is short; long turns are answers or remarks


def is_speaker_line(block: str) -> bool:
    """A short line on its own that looks like a name, e.g. 'Jane Doe' or 'Operator:'."""
    line = block.strip()
    if not line or "\n" in line or len(line) > 60:
        return False
    if line.lower().rstrip(":") in NOT_A_SPEAKER:
        return False
    if re.search(r"[.?!,;]$|\d", line):
        return False
    words = line.rstrip(":").split()
    return 1 <= len(words) <= 7 and words[0][:1].isupper()


def parse_turns(text: str) -> list[tuple[str, str]]:
    """[(speaker, speech)] in order, or [] if the text has no speaker layout."""
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    turns, speaker, speech = [], None, []
    for block in blocks:
        if is_speaker_line(block):
            if speaker and speech:
                turns.append((speaker, " ".join(speech)))
            speaker, speech = block.rstrip(":").strip(), []
        elif speaker:
            speech.append(" ".join(block.split()))
    if speaker and speech:
        turns.append((speaker, " ".join(speech)))
    return turns


def find_qa_turn(turns, is_operator, has_question, word_counts) -> int:
    """Index of the first Q&A turn (len(turns) if the call has no Q&A)."""
    seen_non_operator = False
    for i, (_, speech) in enumerate(turns):
        if is_operator[i] and seen_non_operator and (
                QA_START_RE.search(speech) or INTRO_ONLY_RE.match(speech.strip())):
            return i
        seen_non_operator = seen_non_operator or not is_operator[i]

    # No operator hand-over (e.g. investor relations runs the Q&A): the first
    # new speaker who asks a short question starts it.
    seen = set()
    for i, (speaker, _) in enumerate(turns):
        if is_operator[i]:
            continue
        if seen and speaker not in seen and has_question[i] and word_counts[i] < MAX_QUESTION_WORDS:
            return i
        seen.add(speaker)
    return len(turns)


def segment_by_turns(text: str) -> tuple[str, str] | None:
    """
    Management = everyone who spoke before Q&A, plus anyone answering in Q&A.
    Analyst = a new Q&A speaker who mostly asks questions, or whom the operator
    hands the floor to. Operator turns count for neither.
    Returns (management text, analyst text), or None if the layout isn't there.
    """
    turns = parse_turns(text)
    if len(turns) < MIN_TURNS:
        return None
    is_operator = [speaker.lower() in OPERATOR_NAMES for speaker, _ in turns]
    has_question = ["?" in speech for _, speech in turns]
    word_counts = [len(speech.split()) for _, speech in turns]
    qa_start = find_qa_turn(turns, is_operator, has_question, word_counts)

    management = {speaker for i, (speaker, _) in enumerate(turns[:qa_start]) if not is_operator[i]}
    if not management:
        return None
    qa_turns_by_speaker: dict[str, list[int]] = {}
    for i in range(qa_start, len(turns)):
        if not is_operator[i]:
            qa_turns_by_speaker.setdefault(turns[i][0], []).append(i)

    analysts = set()
    for speaker, indices in qa_turns_by_speaker.items():
        if speaker in management:
            continue
        question_rate = np.mean([has_question[i] for i in indices])
        introduced_by_operator = any(i > 0 and is_operator[i - 1] for i in indices)
        if "analyst" in speaker.lower() or question_rate >= 0.5 or introduced_by_operator:
            analysts.add(speaker)

    management_parts, analyst_parts = [], []
    for i, (speaker, speech) in enumerate(turns):
        if not is_operator[i]:
            (analyst_parts if speaker in analysts else management_parts).append(speech)
    return " ".join(management_parts), " ".join(analyst_parts)


# ── Keyword fallback for text without a speaker layout ─────────────────
QA_MARKER_RE = re.compile(
    r"Questions?\s+and\s+Answers?|Q\s*&\s*A\b|Question\s+Session|Question-and-Answer"
    r"|Analyst\s+Questions?|Questions?\s+from\s+Analysts?", re.IGNORECASE)
# Line patterns that mark a management or an analyst speaker.
MANAGEMENT_LINE_PATTERNS = [
    r"(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+)\s*[-–—]\s*(?:CEO|CFO|COO|CTO|President|Chairman|Chief)",
    r"(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+),\s*(?:CEO|CFO|COO|President|Chairman)",
    r"(?:^|\n)(Operator):", r"(?:^|\n)(Moderator):",
    r"Prepared Remarks?:?", r"Management Discussion:?", r"Opening Remarks?:?",
    r"Company Representatives?:?",
    r"(?:^|\n)(Management):", r"(?:^|\n)(Executive):",
]
ANALYST_LINE_PATTERNS = [
    r"(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+)\s*[-–—]\s*(?:Analyst|Morgan Stanley|Goldman Sachs|JP Morgan"
    r"|Bank of America|Citi|Barclays|UBS|Credit Suisse|Deutsche Bank|Wells Fargo|RBC|BMO)",
    r"(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+),\s*(?:Analyst)",
    r"Q&A|Question-and-Answer|Questions? and Answers?",
    r"Analyst Questions?:?", r"Question Session:?",
    r"(?:^|\n)(Analyst):", r"(?:^|\n)(Question):",
    r"(?:^|\n)Q:", r"(?:^|\n)Question\s+\d+:",
]
MIN_ANALYST_WORDS = 20        # less than this from speaker patterns: fall back to questions
MIN_QUESTIONS = 3             # ... but only if the text has at least this many questions


def find_qa_start(text: str) -> int | None:
    """Character position where Q&A starts, skipping announcements like 'Q&A will follow'."""
    hand_over = QA_START_RE.search(text)
    if hand_over:
        return hand_over.start()
    for marker in QA_MARKER_RE.finditer(text):
        context = text[max(0, marker.start() - 150): marker.end() + 100]
        if not ANNOUNCEMENT_RE.search(context):
            return marker.start()
    return None


def segment_by_speaker_patterns(text: str) -> tuple[str, str]:
    """Assign each line to the last speaker type seen; unclear lines go to management."""
    management_lines, analyst_lines = [], []
    current = "unknown"
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        is_management = any(re.search(p, line, re.IGNORECASE) for p in MANAGEMENT_LINE_PATTERNS)
        is_analyst = any(re.search(p, line, re.IGNORECASE) for p in ANALYST_LINE_PATTERNS)
        if is_management and not is_analyst:
            current = "management"
        elif is_analyst and not is_management:
            current = "analyst"
        (analyst_lines if current == "analyst" else management_lines).append(line)
    return " ".join(management_lines), " ".join(analyst_lines)


def segment_by_keywords(text: str) -> tuple[str, str]:
    """(management text, analyst text) for text without a speaker layout."""
    qa_start = find_qa_start(text)
    if qa_start:   # 0 means the text *starts* with Q&A: treat it as having no sections
        # Analyst = the questions; everything else (remarks + answers) is management.
        qa_section = text[qa_start:]
        questions = re.findall(r"[^.!?\n]*\?", qa_section)
        answers = qa_section
        for question in questions:
            answers = answers.replace(question, " ", 1)
        return text[:qa_start] + " " + answers, " ".join(q.strip() for q in questions)

    management_text, analyst_text = segment_by_speaker_patterns(text)
    if not analyst_text or len(analyst_text.split()) < MIN_ANALYST_WORDS:
        questions = re.findall(r"[^.!?]*\?[^.!?]*", text)
        if len(questions) >= MIN_QUESTIONS:
            analyst_text = " ".join(questions)
            for question in questions:
                management_text = management_text.replace(question, "", 1)
    return management_text, analyst_text


# ── One transcript, and the whole dataset ──────────────────────────────
def segment_transcript(record: dict) -> dict | None:
    """Add management/analyst text and word counts to a cleaned transcript (None if empty)."""
    text = record.get("full_text_cleaned", "")
    if not text:
        return None
    by_turns = segment_by_turns(text)
    if by_turns is not None:
        (management_text, analyst_text), method = by_turns, "turns"
    else:
        (management_text, analyst_text), method = segment_by_keywords(text), "keywords"
    management_text = " ".join(management_text.split())
    analyst_text = " ".join(analyst_text.split())

    management_words = len(management_text.split())
    analyst_words = len(analyst_text.split())
    return {
        **record,
        "management_text": management_text,
        "analyst_text": analyst_text,
        "management_word_count": management_words,
        "analyst_word_count": analyst_words,
        "management_utterances": len(re.findall(r"[.!?]+", management_text)),
        "analyst_utterances": len(re.findall(r"[.!?]+", analyst_text)),
        "management_analyst_ratio": management_words / analyst_words if analyst_words else 0,
        "segmentation_method": method,
        "segmentation_timestamp": datetime.now().isoformat(),
    }


def run() -> list[dict]:
    folder = PROCESSED_DATA_DIR / "transcripts"
    with open(folder / "transcripts_cleaned.json", encoding="utf-8") as f:
        cleaned = json.load(f)
    results = [segment_transcript(record) for record in tqdm(cleaned, desc="Segmenting")]
    segmented = [r for r in results if r is not None]
    if not segmented:
        raise RuntimeError("No transcripts could be segmented.")

    with open(folder / "transcripts_segmented.json", "w", encoding="utf-8") as f:
        json.dump(segmented, f, indent=2, ensure_ascii=False)
    pd.DataFrame(segmented)[["ticker", "company_name", "quarter", "date",
                             "management_word_count", "analyst_word_count",
                             "management_analyst_ratio", "segmentation_timestamp"]].to_csv(
        folder / "transcripts_segmented_metadata.csv", index=False)

    ratios = [t["management_analyst_ratio"] for t in segmented if t["management_analyst_ratio"] > 0]
    by_turns = sum(t["segmentation_method"] == "turns" for t in segmented)
    stats = {
        "total_processed": len(cleaned),
        "successfully_segmented": len(segmented),
        "failed": len(cleaned) - len(segmented),
        "avg_management_words": float(np.mean([t["management_word_count"] for t in segmented])),
        "avg_analyst_words": float(np.mean([t["analyst_word_count"] for t in segmented])),
        "avg_ratio": float(np.mean(ratios)) if ratios else 0,
        "turn_based": by_turns,
        "keyword_based": len(segmented) - by_turns,
    }
    with open(folder / "segmentation_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Segmented %s calls: %d by speaker turns, %d by keywords",
             f"{len(segmented):,}", by_turns, len(segmented) - by_turns)
    return segmented
