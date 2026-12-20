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
Output: data/features/finbert_features.csv (about 1.5 s a call on a CPU; calls whose
        input hasn't changed are reused)
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow

import hashlib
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
def load_tokenizer():
    import transformers
    from transformers import AutoTokenizer

    transformers.logging.set_verbosity_error()   # long inputs are expected before windowing
    return AutoTokenizer.from_pretrained(FINBERT_MODEL)


def load_model():
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if device.type == "cuda":
        model = model.half()                      # faster, and precise enough for this
    return model, device


def input_key(management_window: str, analyst_window: str | None) -> str:
    """Fingerprint of exactly what FinBERT reads for one call (and which FinBERT reads it)."""
    text = "\x00".join([FINBERT_MODEL, management_window, analyst_window or "<no analyst>"])
    return hashlib.md5(text.encode("utf-8")).hexdigest()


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
    tokenizer = load_tokenizer()
    windows = []
    for t in transcripts:
        management, analyst = t.get("management_text") or "", t.get("analyst_text") or ""
        if not management.strip() and not analyst.strip():
            management = t.get("full_text_cleaned") or " "
        windows.append(finbert_inputs(tokenizer, management, analyst))
    keys = [input_key(m, a) for m, a in windows]

    # FinBERT takes about 1.5 seconds a call on a CPU, so a call whose exact input was
    # already scored is reused; only new or changed calls are run.
    output = FEATURES_DIR / "finbert_features.csv"
    saved = pd.read_csv(output) if output.exists() else pd.DataFrame(columns=["input_key"])
    saved = saved.drop_duplicates("input_key").set_index("input_key")
    todo = [i for i, key in enumerate(keys) if key not in saved.index]
    log.info("FinBERT: %s calls, %s already scored, %s to run",
             f"{len(keys):,}", f"{len(keys) - len(todo):,}", f"{len(todo):,}")

    new_rows = {}
    if todo:
        model, device = load_model()
        management_probs, embeddings = encode([windows[i][0] for i in todo], model, tokenizer,
                                              device, "FinBERT management")
        analyst_probs, _ = encode([windows[i][1] for i in todo], model, tokenizer, device,
                                  "FinBERT analyst")
        for i, m, a, e in zip(todo, management_probs, analyst_probs, embeddings, strict=True):
            new_rows[keys[i]] = finbert_feature_dict(m, a, e)

    rows = []
    for t, key in zip(transcripts, keys, strict=True):
        values = new_rows[key] if key in new_rows else saved.loc[key].drop(
            ["ticker", "quarter", "date"]).to_dict()
        rows.append({"ticker": t["ticker"], "quarter": t.get("quarter", ""),
                     "date": t.get("date", ""), **values, "input_key": key})
    features = pd.DataFrame(rows)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    log.info("Saved FinBERT features for %s calls; average management tone %.3f",
             f"{len(features):,}", features["mgmt_sentiment_score"].mean())
    return features
