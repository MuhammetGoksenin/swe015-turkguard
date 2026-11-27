"""Central configuration. Every value can be overridden in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "index"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

# Chunking strategies: "article" (MADDE-aware, default) and "fixed" (baseline)
CHUNK_STRATEGIES = ["article", "fixed"]
DEFAULT_STRATEGY = os.getenv("CHUNK_STRATEGY", "article")
ARTICLE_MAX_CHARS = int(os.getenv("ARTICLE_MAX_CHARS", "1800"))
FIXED_CHUNK_CHARS = int(os.getenv("FIXED_CHUNK_CHARS", "1000"))
FIXED_CHUNK_OVERLAP = int(os.getenv("FIXED_CHUNK_OVERLAP", "200"))

# Models
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
CANDIDATES = int(os.getenv("CANDIDATES", "30"))  # candidates fused / reranked
RRF_K = int(os.getenv("RRF_K", "60"))

# Rate limiting for free-tier API (seconds between LLM calls)
LLM_MIN_INTERVAL = float(os.getenv("LLM_MIN_INTERVAL", "4"))

# Paid-tier list prices (USD per 1M tokens) used ONLY to compute an
# equivalent cost per query. Fill these in from the provider's official
# pricing page and cite the page + date in the report.
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "0"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "0"))

RETRIEVAL_METHODS = ["bm25", "dense", "hybrid", "hybrid_rerank"]
METHOD_LABELS = {
    "bm25": "BM25 (sözcük tabanlı)",
    "dense": "Dense (embedding)",
    "hybrid": "Hybrid (BM25 + Dense, RRF)",
    "hybrid_rerank": "Hybrid + Reranker",
}
