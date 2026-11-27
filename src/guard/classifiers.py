"""Model-based detectors.

Alternative B1 - ProtectAI DeBERTa-v3 prompt-injection classifier (open-source, English-trained,
                 runs locally on CPU). We measure how well it transfers to Turkish attacks.
Alternative B2 - multilingual-e5 + logistic regression trained on deepset/prompt-injections (EN/DE).
Offensive gate - the user's own fine-tuned BERTurk (SWE015 homework, OffensEval-TR 2020),
                 downloaded from the Hugging Face Hub. Blocks abusive messages before the LLM.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from src import config

INJECTION_MODEL = os.getenv("INJECTION_MODEL", "protectai/deberta-v3-base-prompt-injection-v2")
OFFENSIVE_REPO = os.getenv("OFFENSIVE_REPO", "GokseninMuhammet/swe015-chat-moderation-models")
MODELS_DIR = config.ROOT / "models"
E5_LR_PATH = MODELS_DIR / "injection_e5_lr.joblib"


@lru_cache(maxsize=1)
def _injection_pipe():
    from transformers import pipeline
    return pipeline("text-classification", model=INJECTION_MODEL, truncation=True, max_length=512,
                    device="cpu")


def injection_score(text: str) -> float:
    """P(injection) from the DeBERTa classifier (labels: SAFE / INJECTION)."""
    out = _injection_pipe()(text)[0]
    return out["score"] if out["label"].upper().startswith("INJ") else 1.0 - out["score"]


@lru_cache(maxsize=1)
def _offensive():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    local = Path(snapshot_download(OFFENSIVE_REPO, local_dir=str(MODELS_DIR / "offensive"),
                                   allow_patterns=["bert_fp32/*", "thresholds.json"]))
    tok = AutoTokenizer.from_pretrained(local / "bert_fp32")
    model = AutoModelForSequenceClassification.from_pretrained(local / "bert_fp32").eval()
    thr_file = local / "thresholds.json"
    thr = json.loads(thr_file.read_text()).get("bert_fp32", 0.5) if thr_file.exists() else 0.5
    return tok, model, float(thr), torch


def offensive_score(text: str) -> tuple[float, float]:
    """Returns (P(offensive), decision threshold tuned on the homework validation set)."""
    from src.guard.tr_normalize import normalize_for_bert
    tok, model, thr, torch = _offensive()
    enc = tok([normalize_for_bert(text)], truncation=True, max_length=96, return_tensors="pt")
    with torch.inference_mode():
        p = torch.softmax(model(**enc).logits, dim=-1)[0, 1].item()
    return p, thr


# --------------------------------------------------------------------------- Alternative B2
def embed_for_clf(texts: list[str]):
    """multilingual-e5 sentence embeddings (the same model the RAG retriever already loads)."""
    from src.retrieval import get_embedder
    return get_embedder().encode([f"query: {t}" for t in texts], batch_size=32,
                                 normalize_embeddings=True, show_progress_bar=False)


@lru_cache(maxsize=1)
def _e5_lr():
    import joblib
    if not E5_LR_PATH.exists():
        raise FileNotFoundError("Run: python -m eval.guard.train_injection_clf")
    return joblib.load(E5_LR_PATH)


def e5_injection_score(text: str) -> float:
    return float(_e5_lr().predict_proba(embed_for_clf([text]))[0, 1])
