"""
Step 3a: FinBERT tone and embeddings for each call.

Two FinBERT passes per call:
  * management speech (prepared remarks + answers) -> tone + 768-number embedding
  * analyst speech (the questions)                 -> tone
FinBERT reads at most 512 tokens, so each speech is cut to one window. Before
that, legal/administrative sentences ("forward-looking statements", "non-GAAP
reconciliation", "webcast replay") are removed; otherwise the window often
landed on the safe-harbor disclaimer instead of what management said.

The helpers below are shared with the app (src/inference/predictor.py), so
training and live scoring feed FinBERT identical input.

Input:  segmented transcripts (only calls that survived alignment)
Output: data/features/finbert_features.csv (about 85 minutes on a CPU; reused if up to date)
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow

import logging
import re

import pandas as pd
import torch
from tqdm import tqdm

from config import FEATURES_DIR, FINBERT_MODEL
from src.features.nlp_features import load_aligned_transcripts

log = logging.getLogger(__name__)

SKIP_TOKENS = 60          # long texts open with greetings; skip them
WINDOW_TOKENS = 510       # FinBERT's 512 minus the two special tokens
MIN_ANALYST_WORDS = 5     # fewer analyst words than this: no analyst tone
BATCH_SIZE = 32

DISCLAIMER_RE = re.compile(
    r"forward[- ]?looking|safe harbor|securities and exchange commission|\bsec\b|form 10-?[kq]"
    r"|risks? and uncertaint|undertakes? no (?:obligation|duty)|actual results (?:could|may|might)"
    r"|differ materially|results to differ"
    r"|non-?gaap|reconciliation|webcast|replay|being recorded|press release|investor relations"
    r"|(?:posted|available) (?:on|at) (?:our|the) (?:website|investor)",
    re.IGNORECASE,
)


# ── Shared with live inference ─────────────────────────────────────────
def strip_disclaimers(text: str) -> str:
    """Drop sentences that are legal/administrative boilerplate, not business content."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return " ".join(s for s in sentences if not DISCLAIMER_RE.search(s)).strip()


def finbert_window(tokenizer, text: str) -> str:
    """The one window FinBERT reads: skip the opening greeting when the text is long."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) > 2 * SKIP_TOKENS:
        window = token_ids[SKIP_TOKENS:SKIP_TOKENS + WINDOW_TOKENS]
    else:
        window = token_ids[:WINDOW_TOKENS]
    return tokenizer.decode(window, skip_special_tokens=True) or " "


def finbert_inputs(tokenizer, management_text: str, analyst_text: str):
    """(management window, analyst window or None) exactly as FinBERT will see them."""
    management = strip_disclaimers(management_text) or (management_text or " ")
    analyst = strip_disclaimers(analyst_text)
    analyst_window = (finbert_window(tokenizer, analyst)
                      if len(analyst.split()) >= MIN_ANALYST_WORDS else None)
    return finbert_window(tokenizer, management), analyst_window


def finbert_forward(model, tokenizer, texts, device):
    """One batch -> (probabilities [negative, neutral, positive], mean-pooled embeddings)."""
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=512, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        # ProsusAI/finbert orders its labels {0: positive, 1: negative, 2: neutral}:
        # pick columns by label name, never by position.
        index = {name.lower(): int(i) for i, name in model.config.id2label.items()}
        probs = probs[:, [index["negative"], index["neutral"], index["positive"]]]
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        hidden = outputs.hidden_states[-1]
        embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return probs.float().cpu().numpy(), embeddings.float().cpu().numpy()


def finbert_feature_dict(management_probs, analyst_probs, embedding) -> dict:
    """Name FinBERT outputs exactly as the training features are named."""
    management = [float(p) for p in management_probs]
    # No analyst speech: NaN, filled with the training median inside the model pipeline.
    analyst = [float("nan")] * 3 if analyst_probs is None else [float(p) for p in analyst_probs]
    features = {}
    # "" (whole call) repeats management tone: older models were trained on that name.
    for prefix, (negative, neutral, positive) in (("", management), ("mgmt_", management),
                                                  ("analyst_", analyst)):
        features[f"{prefix}sentiment_negative"] = negative
        features[f"{prefix}sentiment_neutral"] = neutral
        features[f"{prefix}sentiment_positive"] = positive
        features[f"{prefix}sentiment_score"] = positive - negative
    features["sentiment_divergence"] = (features["mgmt_sentiment_score"]
                                        - features["analyst_sentiment_score"])
    features.update({f"embedding_{j:03d}": float(v) for j, v in enumerate(embedding)})
    return features


# ── Batch extraction for the training data ─────────────────────────────
def load_model():
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    transformers.logging.set_verbosity_error()   # long inputs are expected before windowing
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if device.type == "cuda":
        model = model.half()                      # faster, and precise enough for this
    return model, tokenizer, device


def encode(texts: list[str | None], model, tokenizer, device, label: str):
    """FinBERT over a list in batches. None entries are skipped and stay None."""
    probs: list = [None] * len(texts)
    embeddings: list = [None] * len(texts)
    todo = [i for i, text in enumerate(texts) if text is not None]
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc=label):
        batch = todo[start:start + BATCH_SIZE]
        batch_probs, batch_embeddings = finbert_forward(
            model, tokenizer, [texts[i] for i in batch], device)
        for j, i in enumerate(batch):
            probs[i], embeddings[i] = batch_probs[j], batch_embeddings[j]
    return probs, embeddings


def run() -> pd.DataFrame:
    transcripts = load_aligned_transcripts()
    keys = [(t["ticker"], t["quarter"]) for t in transcripts]
    output = FEATURES_DIR / "finbert_features.csv"

    # The full run takes over an hour on a CPU: reuse the saved file if it covers the same calls.
    if output.exists():
        saved = pd.read_csv(output)
        if list(zip(saved["ticker"], saved["quarter"], strict=True)) == keys:
            log.info("FinBERT features are up to date (%s calls); delete %s to recompute",
                     f"{len(saved):,}", output.name)
            return saved

    model, tokenizer, device = load_model()
    management_windows, analyst_windows = [], []
    for t in transcripts:
        management, analyst = t.get("management_text") or "", t.get("analyst_text") or ""
        if not management.strip() and not analyst.strip():
            management = t.get("full_text_cleaned") or " "
        management_window, analyst_window = finbert_inputs(tokenizer, management, analyst)
        management_windows.append(management_window)
        analyst_windows.append(analyst_window)

    log.info("Running FinBERT on %s calls (%s with analyst speech) on %s",
             f"{len(transcripts):,}", f"{sum(w is not None for w in analyst_windows):,}", device)
    management_probs, embeddings = encode(management_windows, model, tokenizer, device,
                                          "FinBERT management")
    analyst_probs, _ = encode(analyst_windows, model, tokenizer, device, "FinBERT analyst")

    rows = [{"ticker": t["ticker"], "quarter": t.get("quarter", ""), "date": t.get("date", ""),
             **finbert_feature_dict(m, a, e)}
            for t, m, a, e in zip(transcripts, management_probs, analyst_probs, embeddings,
                                  strict=True)]
    features = pd.DataFrame(rows)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    log.info("Saved FinBERT features for %s calls; average management tone %.3f",
             f"{len(features):,}", features["mgmt_sentiment_score"].mean())
    return features
