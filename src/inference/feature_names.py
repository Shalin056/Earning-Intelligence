"""Readable names for the model's feature columns, shown on the dashboard."""

from __future__ import annotations


def friendly_name(feature: str) -> str:
    """Turn a model column name into words a non-specialist can read.

    finbert_pc1 -> 'FinBERT language pattern 1'
    financial_Gross_Profit -> 'Gross Profit (financials)'
    analyst_lm_negative_count -> 'Analyst word-list negative count'
    """
    if feature.startswith("finbert_pc"):
        return f"FinBERT language pattern {feature[len('finbert_pc'):]}"
    if feature.startswith("financial_"):
        return feature[len("financial_"):].replace("_", " ") + " (financials)"
    speaker = ""
    for prefix, label in (("mgmt_", "Management "), ("analyst_", "Analyst ")):
        if feature.startswith(prefix):
            speaker, feature = label, feature[len(prefix):]
    if feature.startswith("lm_"):
        feature = "word-list " + feature[len("lm_"):]
    elif feature.startswith("sentiment_"):
        feature = "FinBERT tone: " + feature[len("sentiment_"):]
    text = (speaker + feature.replace("_", " ")).strip()
    return text[0].upper() + text[1:]
