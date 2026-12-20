"""
Step 3b: dictionary tone and text statistics for each call.

Tone uses word lists in the spirit of the Loughran-McDonald finance
dictionary (negative, positive, uncertainty, litigious, constraining): each
score is the share of words that fall in a list. Scores are computed for the
whole call, for management only and for analysts only, plus simple text
statistics (length, sentence length, vocabulary) and two "divergence"
features: management tone minus analyst tone. The app reuses `extract_features`.

Input:  segmented transcripts (only calls that survived alignment)
Output: data/features/nlp_features.csv
"""

from __future__ import annotations

import json
import logging
import re

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import FEATURES_DIR, PROCESSED_DATA_DIR

log = logging.getLogger(__name__)

# A compact, hand-picked version of the Loughran-McDonald categories.
LM_WORDS = {
    'negative': [
        # Losses and decline
        'loss', 'losses', 'decline', 'declined', 'declining', 'decrease',
        'decreased', 'decreasing', 'reduction', 'reduced', 'reducing',
        'falling', 'fell', 'fall', 'drop', 'dropped', 'dropping',
        'deteriorate', 'deteriorated', 'deteriorating', 'deterioration',
        'downturn', 'downward', 'downside', 'downgrade', 'downgraded',
        # Risk and uncertainty
        'risk', 'risks', 'risky', 'uncertain', 'uncertainty', 'uncertainties',
        'unpredictable', 'volatile', 'volatility', 'instability', 'unstable',
        'exposure', 'exposed',
        # Challenges
        'challenge', 'challenges', 'challenging', 'difficult', 'difficulty',
        'difficulties', 'struggle', 'struggled', 'struggling', 'obstacle',
        'obstacles', 'headwind', 'headwinds', 'pressure', 'pressures',
        # Weak performance
        'weak', 'weakness', 'weaknesses', 'weakened', 'weaker', 'poor',
        'poorly', 'underperform', 'underperformed', 'underperforming',
        'miss', 'missed', 'shortfall', 'shortfalls', 'deficit', 'deficits',
        'negative', 'negatively', 'adverse', 'adversely', 'adversity',
        # Problems and failures
        'concern', 'concerns', 'concerned', 'concerning', 'problem',
        'problems', 'problematic', 'issue', 'issues', 'fault', 'error',
        'errors', 'failure', 'failures', 'failed', 'failing', 'fail',
        'breakdown', 'disruption', 'disruptions', 'disrupted',
        # Legal and regulatory
        'litigation', 'lawsuit', 'lawsuits', 'penalty', 'penalties',
        'fine', 'fines', 'violation', 'violations', 'breach', 'default',
        'defaulted', 'bankruptcy', 'insolvent', 'insolvency', 'restructuring',
        # Impairment
        'impairment', 'impaired', 'writedown', 'write-down', 'writeoff',
        'write-off', 'obsolete', 'obsolescence',
        # Workforce
        'layoff', 'layoffs', 'downsizing', 'eliminate', 'eliminated',
        'termination', 'severance',
        # Debt
        'debt', 'leverage', 'overleveraged', 'illiquid', 'indebtedness',
        'delinquent', 'overdue', 'unpaid', 'covenant', 'covenants',
        # Market conditions
        'recession', 'slowdown', 'contraction', 'inflation', 'stagflation',
        'correction', 'crash', 'crisis', 'slump', 'stagnation',
    ],
    'positive': [
        # Growth and gains
        'gain', 'gains', 'growth', 'growing', 'grew', 'grow',
        'increase', 'increased', 'increasing', 'expansion', 'expand',
        'expanded', 'expanding', 'improvement', 'improved', 'improving',
        'improve', 'rise', 'rose', 'rising', 'surge', 'surged', 'surging',
        'acceleration', 'accelerated', 'accelerating', 'accelerate',
        # Profitability
        'profit', 'profits', 'profitable', 'profitability', 'margin',
        'margins', 'earnings', 'revenue', 'revenues', 'income',
        'dividend', 'dividends',
        # Performance
        'strong', 'strength', 'strengths', 'stronger', 'strongest',
        'robust', 'solid', 'exceptional', 'excellent', 'outstanding',
        'superior', 'best', 'record', 'highest', 'peak',
        'outperform', 'outperformed', 'outperforming', 'exceed',
        'exceeded', 'exceeding', 'beat', 'beats', 'beating', 'surpass',
        'surpassed', 'surpassing',
        # Strategy and execution
        'opportunity', 'opportunities', 'success', 'successful',
        'successfully', 'achieve', 'achieved', 'achieving', 'accomplish',
        'deliver', 'delivered', 'delivering', 'execute', 'executed',
        'executing', 'execution',
        # Innovation
        'innovation', 'innovative', 'leadership', 'leader', 'leading',
        'competitive', 'advantage', 'advantages', 'differentiate',
        'differentiated', 'unique', 'proprietary',
        # Value
        'value', 'shareholder', 'buyback', 'repurchase', 'acquisition',
        'synergy', 'synergies', 'efficiency', 'efficient', 'optimize',
        'optimized', 'productivity',
        # Momentum
        'momentum', 'traction', 'pipeline', 'backlog', 'demand',
        'adoption', 'penetration', 'win', 'winning', 'won',
        'positive', 'positively', 'benefit', 'benefits',
    ],
    'uncertainty': [
        'uncertain', 'uncertainty', 'uncertainties', 'unpredictable',
        'volatile', 'volatility', 'maybe', 'perhaps', 'possibly',
        'might', 'could', 'may', 'approximate', 'approximately', 'roughly',
        'depend', 'depends', 'depending', 'dependent', 'tentative',
        'preliminary', 'estimate', 'estimated', 'estimates', 'estimating',
        'expect', 'expected', 'expects', 'expecting', 'anticipate',
        'anticipated', 'anticipates', 'anticipating', 'believe', 'believes',
        'believed', 'assuming', 'assumption', 'assumptions', 'appears',
        'seem', 'seems', 'likely', 'unlikely', 'probably', 'possible',
        'potential', 'potentially', 'whether', 'conditional', 'contingent',
        'subject', 'forecast', 'forecasted', 'projection', 'projected',
        'guidance', 'outlook', 'scenario', 'scenarios', 'risk', 'risks',
        'variable', 'variability',
    ],
    'litigious': [
        'lawsuit', 'lawsuits', 'litigation', 'litigations', 'court',
        'courts', 'judge', 'jury', 'trial', 'trials', 'settlement',
        'settlements', 'settle', 'settled', 'sue', 'sued', 'suing',
        'plaintiff', 'plaintiffs', 'defendant', 'defendants', 'attorney',
        'attorneys', 'counsel', 'legal', 'claim', 'claims', 'complaint',
        'complaints', 'allege', 'alleged', 'alleges', 'allegation',
        'allegations', 'arbitration', 'verdict', 'judgment', 'damages',
        'indemnify', 'indemnification', 'regulatory', 'investigation',
        'subpoena', 'class', 'action',
    ],
    'constraining': [
        'must', 'shall', 'required', 'requirement', 'requirements',
        'obligation', 'obligations', 'obligated', 'mandate', 'mandated',
        'mandatory', 'need', 'needs', 'necessary', 'necessity',
        'compel', 'compelled', 'force', 'forced', 'prohibit', 'prohibited',
        'prohibits', 'prohibition', 'restrict', 'restricted', 'restricts',
        'restriction', 'restrictions', 'limit', 'limited', 'limits',
        'limitation', 'limitations', 'constrain', 'constrained',
        'constraint', 'constraints', 'regulate', 'regulated', 'regulation',
        'regulations', 'comply', 'compliance', 'compel', 'bound', 'binding',
    ]
}

LM_SETS = {category: set(words) for category, words in LM_WORDS.items()}
CATEGORIES = ["negative", "positive", "uncertainty", "litigious", "constraining"]


def tokenize(text: str) -> list[str]:
    """Lower-case words with punctuation removed."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def tone_scores(text: str) -> dict:
    """Share of words in each category, a few raw counts, and net tone (positive - negative)."""
    words = tokenize(text)
    counts = {c: sum(word in LM_SETS[c] for word in words) for c in CATEGORIES}
    total = len(words)
    if total == 0:
        return {**{f"lm_{c}": 0 for c in CATEGORIES},
                "lm_negative_count": 0, "lm_positive_count": 0, "lm_uncertainty_count": 0,
                "lm_net_sentiment": 0}
    return {
        **{f"lm_{c}": counts[c] / total for c in CATEGORIES},
        "lm_negative_count": counts["negative"],
        "lm_positive_count": counts["positive"],
        "lm_uncertainty_count": counts["uncertainty"],
        "lm_net_sentiment": (counts["positive"] - counts["negative"]) / total,
    }


def text_statistics(text: str) -> dict:
    words = tokenize(text)
    sentences = len([s for s in text.split(".") if s.strip()])
    unique = len(set(words))
    return {
        "word_count": len(words),
        "char_count": len(text),
        "sentence_count": sentences,
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
        "avg_sentence_length": len(words) / sentences if sentences else 0,
        "unique_words": unique,
        "lexical_diversity": unique / len(words) if words else 0,
        "question_count": text.count("?"),
    }


def extract_features(transcript: dict) -> dict:
    """All dictionary and text features for one segmented transcript."""
    management = transcript.get("management_text") or ""
    analyst = transcript.get("analyst_text") or ""
    if not management.strip() and not analyst.strip():
        management = transcript.get("full_text_cleaned") or ""     # no speaker split available
    full = management + " " + analyst

    full_tone, management_tone, analyst_tone = (tone_scores(t) for t in (full, management, analyst))
    management_stats, analyst_stats = text_statistics(management), text_statistics(analyst)
    return {
        "ticker": transcript["ticker"],
        "quarter": transcript.get("quarter", ""),
        "date": transcript.get("date", ""),
        **full_tone,
        **{f"mgmt_{k}": v for k, v in management_tone.items()},
        **{f"analyst_{k}": v for k, v in analyst_tone.items()},
        **text_statistics(full),
        **{f"mgmt_{k}": management_stats[k]
           for k in ("word_count", "sentence_count", "avg_word_length")},
        **{f"analyst_{k}": analyst_stats[k]
           for k in ("word_count", "sentence_count", "avg_word_length")},
        "lm_sentiment_divergence":
            management_tone["lm_net_sentiment"] - analyst_tone["lm_net_sentiment"],
        "uncertainty_divergence":
            management_tone["lm_uncertainty"] - analyst_tone["lm_uncertainty"],
    }


def load_aligned_transcripts() -> list[dict]:
    """Segmented transcripts for the calls that made it into the aligned dataset."""
    aligned = pd.read_csv(PROCESSED_DATA_DIR / "aligned" / "aligned_data.csv")
    keep = set(zip(aligned["ticker"], aligned["quarter"], strict=True))
    with open(PROCESSED_DATA_DIR / "transcripts" / "transcripts_segmented.json",
              encoding="utf-8") as f:
        transcripts = json.load(f)
    return [t for t in transcripts if (t["ticker"], t["quarter"]) in keep]


def run() -> pd.DataFrame:
    transcripts = load_aligned_transcripts()
    features = pd.DataFrame([extract_features(t) for t in tqdm(transcripts, desc="NLP features")])
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_DIR / "nlp_features.csv", index=False)
    log.info("Dictionary tone and text statistics for %s calls (%d columns)",
             f"{len(features):,}", len(features.columns) - 3)
    return features
