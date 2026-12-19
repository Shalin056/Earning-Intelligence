"""
Checks a pasted or uploaded transcript before the model scores it.

The limits come from the 6,869 real transcripts used for training:
  words per call      264 .. 40,179   (99% have more than 2,000)
  characters per call 1,721 .. 226,947
  common English words >= 22% of all words in every call
So nothing here rejects a real earnings call, but junk input (a single word,
a table of numbers, another language, a web page) gets a clear message
instead of a confident-looking score.
"""

from __future__ import annotations

import re

MAX_CHARS = 300_000         # longer input is cut (largest real call: ~227k characters)
MIN_WORDS = 200             # shorter input is rejected
SHORT_WORDS = 1_000         # shorter input is scored, with a warning
MIN_ENGLISH_SHARE = 0.15    # share of very common English words (real calls: 0.22 or more)

COMMON_WORDS = {
    "the", "and", "to", "of", "we", "a", "in", "our", "is", "that",
    "for", "you", "it", "on", "this", "with", "are", "as", "be", "have",
}


def strip_html(text: str) -> str:
    """Remove scripts, styles and tags, in case a web page was pasted."""
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return text.replace("&nbsp;", " ").replace("&amp;", "&")


def check_transcript(text: str | None) -> tuple[str, list[str]]:
    """
    Return (text ready for the model, warnings).
    Raises ValueError with a user-friendly message if the text can't be scored.
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    warnings = []

    if re.search(r"<\s*(html|body|div|p|span|script)\b", text, re.IGNORECASE):
        text = strip_html(text)
        warnings.append("HTML tags were removed from the pasted text.")

    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        warnings.append(f"The text was longer than any real call, so only the first "
                        f"{MAX_CHARS:,} characters were used.")

    words = text.split()
    if len(words) < MIN_WORDS:
        raise ValueError(
            f"This is too short to be an earnings call ({len(words):,} word{'' if len(words) == 1 else 's'}). "
            "Paste a full transcript; real calls are usually 5,000 to 15,000 words.")

    letters_only = re.findall(r"[a-z']+", text.lower())
    english_share = sum(w in COMMON_WORDS for w in letters_only) / max(len(letters_only), 1)
    if english_share < MIN_ENGLISH_SHARE:
        raise ValueError(
            "This doesn't look like an English earnings-call transcript. "
            "The model was trained on English S&P 500 calls only.")

    if len(words) < SHORT_WORDS:
        warnings.append(f"Only {len(words):,} words: shorter than 99% of the calls the model "
                        "was trained on, so treat the score with extra caution.")
    return text, warnings
