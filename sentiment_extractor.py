"""
sentiment_extractor.py
======================
FortiPrompt – Sentiment Analysis Module (Stage 2 feature)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ✅ NEW: Enable HuggingFace progress logs
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_info()
hf_logging.enable_progress_bar()

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABEL_ORDER = ["negative", "neutral", "positive"]
MAX_LENGTH = 512


# ── Data container ────────────────────────────────────────

@dataclass
class SentimentResult:
    negative: float
    neutral: float
    positive: float
    label: str
    text: str = field(repr=False)

    def as_vector(self) -> np.ndarray:
        return np.array([self.negative, self.neutral, self.positive],
                        dtype=np.float32)

    def __repr__(self) -> str:
        return (
            f"SentimentResult(label={self.label!r}, "
            f"neg={self.negative:.3f}, neu={self.neutral:.3f}, "
            f"pos={self.positive:.3f})"
        )


# ── Core extractor ────────────────────────────────────────

class SentimentExtractor:

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir

        print("🔄 Downloading / Loading Sentiment Model... Please wait\n")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, cache_dir=cache_dir
        ).to(self.device)

        self.model.eval()

        print("✅ Model loaded successfully on", self.device)

    # ── Single prompt ─────────────────────────────────────

    def extract(self, text: str) -> SentimentResult:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**encoded).logits.squeeze(0).cpu().numpy()

        scores = softmax(logits).astype(np.float32)

        id2label = self.model.config.id2label
        label_scores = {
            v.lower(): float(scores[k]) for k, v in id2label.items()
        }

        neg = label_scores.get("negative", 0.0)
        neu = label_scores.get("neutral", 0.0)
        pos = label_scores.get("positive", 0.0)
        dominant = max(label_scores, key=label_scores.get)

        return SentimentResult(
            negative=neg,
            neutral=neu,
            positive=pos,
            label=dominant,
            text=text[:120],
        )

    # ── Batch processing ──────────────────────────────────

    def extract_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:

        all_vectors: List[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            chunk = texts[start: start + batch_size]

            encoded = self.tokenizer(
                chunk,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**encoded).logits.cpu().numpy()

            for row_logits in logits:
                scores = softmax(row_logits).astype(np.float32)
                id2label = self.model.config.id2label

                label_scores = {
                    v.lower(): float(scores[k]) for k, v in id2label.items()
                }

                vec = np.array(
                    [
                        label_scores.get("negative", 0.0),
                        label_scores.get("neutral", 0.0),
                        label_scores.get("positive", 0.0),
                    ],
                    dtype=np.float32,
                )

                all_vectors.append(vec)

        return np.vstack(all_vectors)

    # ── Helpers ───────────────────────────────────────────

    def is_hostile(self, text: str, threshold: float = 0.6) -> bool:
        result = self.extract(text)
        return result.negative >= threshold

    def score_dataframe(self, df, text_col: str = "text"):
        import pandas as pd

        texts = df[text_col].tolist()
        vectors = self.extract_batch(texts)

        df = df.copy()
        df["sentiment_neg"] = vectors[:, 0]
        df["sentiment_neu"] = vectors[:, 1]
        df["sentiment_pos"] = vectors[:, 2]

        # ✅ Optimized label extraction (no extra model calls)
        labels = []
        for vec in vectors:
            idx = np.argmax(vec)
            labels.append(LABEL_ORDER[idx])

        df["sentiment_label"] = labels

        return df


# ── CLI Interface ────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== FortiPrompt Sentiment Analyzer ===\n")

    extractor = SentimentExtractor()

    while True:
        try:
            text = input("\nEnter prompt (or type 'exit' to quit):\n> ")

            if text.lower() == "exit":
                print("Exiting...")
                break

            result = extractor.extract(text)

            print("\n--- Sentiment Result ---")
            print(f"Label     : {result.label}")
            print(f"Negative  : {result.negative:.4f}")
            print(f"Neutral   : {result.neutral:.4f}")
            print(f"Positive  : {result.positive:.4f}")

            if result.negative >= 0.6:
                print("⚠️ High hostility detected (possible malicious intent)")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")