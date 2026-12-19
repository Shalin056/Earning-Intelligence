"""
Phase 3A: FinBERT feature extraction.

Two FinBERT passes per call (batched, cached):
  * management speech (prepared remarks + Q&A answers) -> sentiment + 768-d embedding
  * analyst speech (Q&A questions)                     -> sentiment
Before windowing, safe-harbor / admin sentences ("forward-looking statements",
"non-GAAP reconciliation", "webcast replay"...) are removed. Previously the
single 510-token window landed on that legal disclaimer for most calls, so the
features described boilerplate rather than what management actually said.
The same input builder is used for live inference (src/inference/predictor.py).
"""

import os
os.environ.setdefault("USE_TF", "0")  # don't let transformers import TensorFlow

import pandas as pd
import numpy as np
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
from datetime import datetime
import sys
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config import PROCESSED_DATA_DIR, FEATURES_DIR, LOGS_DIR

def finbert_window(tokenizer, full_text: str) -> str:
    """
    The single 510-token window FinBERT sees per transcript: skip the first 60
    tokens (operator greeting boilerplate) for long texts. Shared by training
    feature extraction and live inference so both see identical input.
    """
    token_ids = tokenizer.encode(full_text, add_special_tokens=False)
    window = token_ids[60:570] if len(token_ids) > 120 else token_ids[:510]
    return tokenizer.decode(window, skip_special_tokens=True) or " "


def finbert_forward(model, tokenizer, texts, device):
    """One batched FinBERT pass -> (softmax probs [negative, neutral, positive], mean-pooled embeddings)."""
    inputs = tokenizer(texts, return_tensors='pt', truncation=True,
                       max_length=512, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        # ProsusAI/finbert's head is ordered {0: positive, 1: negative, 2: neutral};
        # reorder to [negative, neutral, positive] by label name, never by position.
        label_idx = {v.lower(): int(k) for k, v in model.config.id2label.items()}
        probs = probs[:, [label_idx["negative"], label_idx["neutral"], label_idx["positive"]]]
        mask = inputs['attention_mask'].unsqueeze(-1).float()
        last_hidden = outputs.hidden_states[-1]
        embeddings = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return probs.float().cpu().numpy(), embeddings.float().cpu().numpy()


_DISCLAIMER_RE = __import__("re").compile(
    r"forward[- ]?looking|safe harbor|securities and exchange commission|\bsec\b|form 10-?[kq]"
    r"|risks? and uncertaint|undertakes? no (?:obligation|duty)|actual results (?:could|may|might)"
    r"|differ materially|results to differ"
    r"|non-?gaap|reconciliation|webcast|replay|being recorded|press release|investor relations"
    r"|(?:posted|available) (?:on|at) (?:our|the) (?:website|investor)",
    __import__("re").IGNORECASE,
)


def strip_disclaimers(text: str) -> str:
    """Drop sentences that are legal/administrative boilerplate, not business content."""
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return " ".join(s for s in sentences if not _DISCLAIMER_RE.search(s)).strip()


def finbert_inputs(tokenizer, management_text: str, analyst_text: str):
    """(management window, analyst window or None) exactly as FinBERT will see them."""
    mgmt = strip_disclaimers(management_text) or (management_text or " ")
    analyst = strip_disclaimers(analyst_text)
    return (finbert_window(tokenizer, mgmt),
            finbert_window(tokenizer, analyst) if len(analyst.split()) >= 5 else None)


def finbert_feature_dict(mgmt_probs, analyst_probs, embedding) -> dict:
    """Name FinBERT outputs exactly as the training features are named."""
    out = {}
    m_neg, m_neu, m_pos = (float(v) for v in mgmt_probs)
    if analyst_probs is None:
        a_neg = a_neu = a_pos = float("nan")  # no analyst speech: median-imputed later
    else:
        a_neg, a_neu, a_pos = (float(v) for v in analyst_probs)
    for prefix, (neg, neu, pos) in (("", (m_neg, m_neu, m_pos)),
                                    ("mgmt_", (m_neg, m_neu, m_pos)),
                                    ("analyst_", (a_neg, a_neu, a_pos))):
        out[f"{prefix}sentiment_negative"] = neg
        out[f"{prefix}sentiment_neutral"] = neu
        out[f"{prefix}sentiment_positive"] = pos
        out[f"{prefix}sentiment_score"] = pos - neg
    # management tone minus analyst tone (NaN when there is no analyst speech)
    out["sentiment_divergence"] = out["mgmt_sentiment_score"] - out["analyst_sentiment_score"]
    out.update({f"embedding_{j:03d}": float(v) for j, v in enumerate(embedding)})
    return out


class FinBERTExtractor:
    """
    Extracts features from earnings call transcripts using FinBERT (ULTRA-OPTIMIZED)
    """
    
    def __init__(self, batch_size=32):
        self.transcripts_dir = PROCESSED_DATA_DIR / 'transcripts'
        self.aligned_dir = PROCESSED_DATA_DIR / 'aligned'
        self.output_dir = FEATURES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = LOGS_DIR / 'features' / 'finbert_extraction.log'
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = batch_size
        
        # Initialize FinBERT
        print("🤖 Loading FinBERT model...")
        self.model_name = "ProsusAI/finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        # Optimization: Set to half precision if GPU available
        if self.device.type == 'cuda':
            self.model = self.model.half()
        
        print(f"✅ FinBERT loaded on device: {self.device}")
        print(f"⚡ Batch size: {self.batch_size}")
        print(f"⚡ Mode: management + analyst passes")
        print()
        
        self.extraction_stats = {
            'total_transcripts': 0,
            'successfully_extracted': 0,
            'failed': 0
        }
    
    def load_aligned_transcripts(self):
        """Load ONLY transcripts that match aligned data"""
        print("="*60)
        print("PHASE 3A: FINBERT FEATURE EXTRACTION (ULTRA-OPTIMIZED)")
        print("="*60)
        print()
        print("📂 Loading aligned transcripts...")
        
        aligned_file = self.aligned_dir / 'aligned_data.csv'
        if not aligned_file.exists():
            print(f"❌ Aligned data not found: {aligned_file}")
            return None
        
        aligned_df = pd.read_csv(aligned_file)
        aligned_keys = set(zip(aligned_df['ticker'], aligned_df['quarter']))
        
        print(f"✅ Found {len(aligned_keys)} aligned transcript references")
        
        transcripts_file = self.transcripts_dir / 'transcripts_segmented.json'
        if not transcripts_file.exists():
            print(f"❌ Transcripts not found: {transcripts_file}")
            return None
        
        with open(transcripts_file, 'r', encoding='utf-8') as f:
            all_transcripts = json.load(f)
        
        transcripts = [
            t for t in all_transcripts 
            if (t['ticker'], t['quarter']) in aligned_keys
        ]
        
        print(f"✅ Loaded {len(transcripts)} transcripts (matching aligned data)")
        print(f"   (Filtered from {len(all_transcripts)} total)")
        print()
        
        self.extraction_stats['total_transcripts'] = len(transcripts)
        return transcripts
    
    
    def _run_batch(self, batch_texts):
        """Run one FinBERT batch - returns probs and embeddings"""
        return finbert_forward(self.model, self.tokenizer, batch_texts, self.device)
    
    def prepare_texts(self, transcripts):
        """Management and analyst windows for every transcript."""
        mgmt_texts, analyst_texts, metadata = [], [], []
        for transcript in transcripts:
            mgmt = (transcript.get('management_text') or '')
            analyst = (transcript.get('analyst_text') or '')
            if not mgmt.strip() and not analyst.strip():
                mgmt = transcript.get('full_text_cleaned') or transcript.get('full_text') or ' '
            m_win, a_win = finbert_inputs(self.tokenizer, mgmt, analyst)
            mgmt_texts.append(m_win)
            analyst_texts.append(a_win)
            metadata.append({
                'ticker': transcript['ticker'],
                'quarter': transcript.get('quarter', ''),
                'date': transcript.get('date', ''),
            })
        return mgmt_texts, analyst_texts, metadata

    def _encode_all(self, texts, desc):
        """Batched FinBERT over a list (None entries are skipped)."""
        probs_out = [None] * len(texts)
        embs_out = [None] * len(texts)
        idx = [i for i, t in enumerate(texts) if t is not None]
        for k in tqdm(range(0, len(idx), self.batch_size), desc=desc):
            chunk = idx[k:k + self.batch_size]
            try:
                probs, embs = self._run_batch([texts[i] for i in chunk])
                for j, i in enumerate(chunk):
                    probs_out[i], embs_out[i] = probs[j], embs[j]
            except Exception as ex:
                print(f'   ⚠️  Batch error: {ex}')
                self.extraction_stats['failed'] += len(chunk)
        return probs_out, embs_out

    def extract_all_features(self, transcripts):
        """Two FinBERT passes per call: management speech and analyst speech."""
        print("="*60)
        print("🤖 EXTRACTING FINBERT FEATURES (management + analyst passes)")
        print("="*60)
        print()

        cache_path = self.output_dir / 'finbert_features.csv'
        if cache_path.exists():
            cached = pd.read_csv(cache_path)
            if len(cached) == len(transcripts):
                print(f"⚡ CACHE HIT — {len(cached)} records already extracted "
                      f"(delete {cache_path.name} to force re-extraction)")
                self.extraction_stats['successfully_extracted'] = len(cached)
                return cached.to_dict('records')

        print(f"📊 Processing {len(transcripts)} transcripts on {self.device}, batch {self.batch_size}")
        import transformers
        transformers.logging.set_verbosity_error()  # >512-token inputs are expected pre-windowing
        mgmt_texts, analyst_texts, metadata = self.prepare_texts(transcripts)
        n_analyst = sum(t is not None for t in analyst_texts)
        print(f"   Analyst windows: {n_analyst}/{len(transcripts)}")

        m_probs, m_embs = self._encode_all(mgmt_texts, "FinBERT management")
        a_probs, _ = self._encode_all(analyst_texts, "FinBERT analyst")

        all_features = []
        for meta, mp, emb, ap in zip(metadata, m_probs, m_embs, a_probs):
            if mp is None:  # failed batch: neutral placeholder, zero embedding
                mp, emb = np.array([1/3, 1/3, 1/3]), np.zeros(768, dtype=np.float32)
            all_features.append({**meta, **finbert_feature_dict(mp, ap, emb)})
            self.extraction_stats['successfully_extracted'] += 1

        print()
        print(f"Total transcripts:       {self.extraction_stats['total_transcripts']}")
        print(f"Successfully extracted:  {self.extraction_stats['successfully_extracted']}")
        print(f"Failed (batch errors):   {self.extraction_stats['failed']}")
        print()
        return all_features
    
    def save_features(self, features):
        """Save extracted features"""
        if not features:
            print("❌ No features to save")
            return False
        
        try:
            print("="*60)
            print("💾 SAVING FINBERT FEATURES")
            print("="*60)
            print()
            
            features_df = pd.DataFrame(features)
            
            # Save main CSV
            csv_path = self.output_dir / 'finbert_features.csv'
            features_df.to_csv(csv_path, index=False)
            print(f"✅ Features saved: {csv_path}")
            print(f"   Size: {csv_path.stat().st_size / (1024*1024):.2f} MB")
            print(f"   Records: {len(features_df):,}")
            print(f"   Features: {len(features_df.columns)}")
            
            # Save metadata
            metadata_cols = ['ticker', 'quarter', 'date', 'sentiment_score', 
                           'mgmt_sentiment_score', 'analyst_sentiment_score', 
                           'sentiment_divergence']
            metadata_df = features_df[metadata_cols]
            
            metadata_path = self.output_dir / 'finbert_features_metadata.csv'
            metadata_df.to_csv(metadata_path, index=False)
            print(f"✅ Metadata saved: {metadata_path}")
            
            # Save statistics
            stats_path = self.output_dir / 'finbert_extraction_stats.json'
            with open(stats_path, 'w') as f:
                json.dump(self.extraction_stats, f, indent=2)
            print(f"✅ Statistics saved: {stats_path}")
            
            print()
            print("📊 FEATURE SUMMARY:")
            print(f"   Sentiment features: 13")
            print(f"   Embedding dimensions: 768")
            print(f"   Total features: {len(features_df.columns)}")
            print()
            
            print("📈 SENTIMENT STATISTICS:")
            print(f"   Average sentiment score: {features_df['sentiment_score'].mean():.3f}")
            print(f"   Sentiment std: {features_df['sentiment_score'].std():.3f}")
            pos_count = (features_df['sentiment_score'] > 0).sum()
            neg_count = (features_df['sentiment_score'] < 0).sum()
            print(f"   Positive transcripts: {pos_count} ({pos_count/len(features_df)*100:.1f}%)")
            print(f"   Negative transcripts: {neg_count} ({neg_count/len(features_df)*100:.1f}%)")
            print()
            
            return True
            
        except Exception as e:
            print(f"❌ Error saving features: {e}")
            return False
    
    def run(self):
        """Execute complete FinBERT feature extraction workflow"""
        transcripts = self.load_aligned_transcripts()
        
        if transcripts is None:
            print("❌ Feature extraction failed")
            return False
        
        features = self.extract_all_features(transcripts)
        success = self.save_features(features)
        
        if success:
            print("="*60)
            print("✅ PHASE 3A COMPLETE")
            print("="*60)
            print()
            print(f"📁 Features saved to: {self.output_dir}")
            print(f"📝 Log saved to: {self.log_file}")
            print()
            print("✅ Ready for Phase 3B: Additional NLP Features")
            print()
        
        return success

def main():
    """Main execution"""
    extractor = FinBERTExtractor(batch_size=32)
    success = extractor.run()
    return success

if __name__ == "__main__":
    main()