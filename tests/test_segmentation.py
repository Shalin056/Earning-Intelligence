"""Regression tests for the speaker-segmentation bug (Q&A split at the operator's intro)."""

import pytest

from src.preprocessing.speaker_segmenter import SpeakerSegmenter
from src.preprocessing.transcript_cleaner import TranscriptCleaner

INTRO_ANNOUNCES_QA = """Toy Corp (TOY) Q2 2024 Earnings Conference Call

Conference Call Participants

Jane Doe
John Roe
Alex Smith

Operator

Welcome to the Toy Corp call. All participants are in listen-only mode. A question-and-answer session will follow the formal presentation.

Jane Doe

Revenue grew twelve percent and margins expanded. We are raising guidance for the full year because demand stayed strong across every region we serve.

John Roe

Gross margin was forty five percent. Free cash flow was a record and we bought back shares during the quarter.

Operator

Thank you. Our first question comes from Alex Smith with Big Bank.

Alex Smith

Can you talk about pricing? How sustainable is the margin expansion?

Jane Doe

Pricing has held well and we expect it to persist into next year.

Operator

Our next question comes from Pat Lee with Other Bank.

Pat Lee

What drove the buyback timing?

John Roe

We had excess cash and saw good value in our shares.
"""


@pytest.fixture(scope="module")
def seg():
    return SpeakerSegmenter()


def _segment(seg, text):
    cleaned = TranscriptCleaner().clean_transcript(
        {"ticker": "TOY", "full_text": text, "prepared_remarks": text, "qa_section": ""})
    return seg.segment_transcript(cleaned)


def test_cleaner_keeps_line_structure():
    cleaned, _ = TranscriptCleaner().normalize_text("Jane Doe\n\n\n  Revenue   grew.\t Margins rose.")
    assert cleaned == "Jane Doe\n\nRevenue grew. Margins rose."


def test_intro_announcement_does_not_start_qa(seg):
    out = _segment(seg, INTRO_ANNOUNCES_QA)
    assert out["segmentation_method"] == "turns"
    mgmt, analyst = out["management_text"], out["analyst_text"]
    # prepared remarks AND management's Q&A answers are management text
    assert "raising guidance" in mgmt and "record" in mgmt
    assert "Pricing has held well" in mgmt and "excess cash" in mgmt
    # analyst text is exactly the two analysts' questions
    assert "How sustainable" in analyst and "buyback timing" in analyst
    assert "raising guidance" not in analyst
    # the operator is in neither
    assert "listen-only" not in mgmt + analyst and "next question" not in mgmt + analyst


def test_ir_led_qa_without_operator_handover(seg):
    text = """Operator

Welcome. I will now turn the call over to Kim Park, head of investor relations.

Kim Park

Thanks. With me is our CEO Sam Wu.

Sam Wu

Results were strong and bookings hit a record level this quarter across all segments of the business.

Kim Park

We will now take questions from the analyst community.

Dana Fox

Thanks for taking my question. Is the bookings growth sustainable?

Sam Wu

We think so, given the backlog.

Lee Ray

How should we think about costs next year?

Sam Wu

Costs should grow slower than revenue.
"""
    out = _segment(seg, text)
    assert "sustainable?" in out["analyst_text"] and "costs next year" in out["analyst_text"]
    assert "given the backlog" in out["management_text"]
    assert "record level" in out["management_text"]


def test_unstructured_text_falls_back_without_using_the_intro(seg):
    flat = " ".join(INTRO_ANNOUNCES_QA.split())  # all line structure lost
    out = _segment(seg, flat)
    assert out["segmentation_method"] == "keywords"
    assert "raising guidance" in out["management_text"]
    assert "How sustainable is the margin expansion?" in out["analyst_text"]
    assert out["management_word_count"] > out["analyst_word_count"]
