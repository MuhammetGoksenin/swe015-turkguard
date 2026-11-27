"""Retrieval: BM25, dense (ChromaDB), hybrid (RRF) and hybrid + cross-encoder rerank.

Build the vector index once with:  python -m src.retrieval --build
"""
from __future__ import annotations

import argparse
import re
import time
from functools import lru_cache

import snowballstemmer
from rank_bm25 import BM25Okapi

from src import config
from src.ingest import load_chunks

_STEMMER = snowballstemmer.stemmer("turkish")
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")
# small Turkish stop-word list (function words only)
_STOP = set("""ve veya ile ya da de da ki bu şu o bir için olarak olan olup gibi kadar
her ise ancak üzere göre ilgili tarafından ne mi mı mu mü nasıl hangi kaç neden""".split())


def tokenize(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.translate(_TR_LOWER).lower())
    toks = [t for t in toks if t not in _STOP]
    return _STEMMER.stemWords(toks)


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, max_length=512)


def _e5(prefix: str, texts: list[str]) -> list[str]:
    return [f"{prefix}: {t}" for t in texts] if "e5" in config.EMBED_MODEL.lower() else texts


def embed_passages(texts: list[str]):
    return get_embedder().encode(_e5("passage", texts), batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=True)


def embed_query(text: str):
    return get_embedder().encode(_e5("query", [text]), normalize_embeddings=True)[0]


def _chroma_client():
    import chromadb
    from chromadb.config import Settings
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma"),
                                     settings=Settings(anonymized_telemetry=False))


def _collection_name(strategy: str) -> str:
    model = re.sub(r"[^a-zA-Z0-9]+", "-", config.EMBED_MODEL.split("/")[-1]).strip("-")
    return f"{strategy}-{model}"[:60]


def build_index(strategy: str) -> int:
    chunks = load_chunks(strategy)
    client = _chroma_client()
    name = _collection_name(strategy)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    # embed title + heading + text so the vector knows which regulation it belongs to
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    embs = embed_passages(texts)
    for i in range(0, len(chunks), 500):
        batch = chunks[i:i + 500]
        col.add(ids=[c["id"] for c in batch],
                embeddings=[e.tolist() for e in embs[i:i + 500]],
                documents=[c["text"] for c in batch],
                metadatas=[{"doc_id": c["doc_id"], "article": c["article"]} for c in batch])
    return len(chunks)


def index_exists(strategy: str) -> bool:
    try:
        return _chroma_client().get_collection(_collection_name(strategy)).count() > 0
    except Exception:
        return False


class Retriever:
    def __init__(self, strategy: str = config.DEFAULT_STRATEGY):
        self.strategy = strategy
        self.chunks = load_chunks(strategy)
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(f"{c['title']} {c['text']}") for c in self.chunks])
        self._col = None

    @property
    def col(self):
        if self._col is None:
            self._col = _chroma_client().get_collection(_collection_name(self.strategy))
        return self._col

    # --- individual methods -------------------------------------------------
    def search_bm25(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i]["id"], float(scores[i])) for i in order]

    def search_dense(self, query: str, k: int) -> list[tuple[str, float]]:
        res = self.col.query(query_embeddings=[embed_query(query).tolist()], n_results=k)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def search_hybrid(self, query: str, k: int) -> list[tuple[str, float]]:
        n = config.CANDIDATES
        fused: dict[str, float] = {}
        for ranking in (self.search_bm25(query, n), self.search_dense(query, n)):
            for rank, (cid, _) in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def search_hybrid_rerank(self, query: str, k: int) -> list[tuple[str, float]]:
        cands = self.search_hybrid(query, config.CANDIDATES)
        pairs = [(query, self.by_id[cid]["text"]) for cid, _ in cands]
        scores = get_reranker().predict(pairs)
        ranked = sorted(zip([c for c, _ in cands], scores), key=lambda x: -x[1])
        return [(cid, float(s)) for cid, s in ranked[:k]]

    # --- public API -----------------------------------------------------------
    def search(self, query: str, method: str = "hybrid_rerank", k: int = config.TOP_K):
        fn = {"bm25": self.search_bm25, "dense": self.search_dense,
              "hybrid": self.search_hybrid, "hybrid_rerank": self.search_hybrid_rerank}[method]
        t0 = time.perf_counter()
        hits = fn(query, k)
        ms = (time.perf_counter() - t0) * 1000
        results = [dict(self.by_id[cid], score=score, rank=r + 1)
                   for r, (cid, score) in enumerate(hits)]
        return results, ms


def warmup():
    """Load models once so the first demo query is not slow."""
    get_embedder().encode(["query: ısınma"])
    get_reranker().predict([("ısınma", "ısınma")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="(re)build vector indexes")
    ap.add_argument("--query", help="run a test query")
    ap.add_argument("--method", default="hybrid_rerank", choices=config.RETRIEVAL_METHODS)
    ap.add_argument("--strategy", default=config.DEFAULT_STRATEGY, choices=config.CHUNK_STRATEGIES)
    a = ap.parse_args()
    if a.build:
        for s in config.CHUNK_STRATEGIES:
            print(s, "->", build_index(s), "chunks indexed")
    if a.query:
        hits, ms = Retriever(a.strategy).search(a.query, a.method)
        print(f"{ms:.0f} ms")
        for h in hits:
            print(f"#{h['rank']} {h['score']:.3f} | {h['title']} | MADDE {h['article']} | s.{h['page']}")
            print("   ", h["text"][:160].replace("\n", " "))
