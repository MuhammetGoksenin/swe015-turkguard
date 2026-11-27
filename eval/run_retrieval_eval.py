"""Retrieval evaluation: Recall@1/3/5, MRR@10 and latency for every
(chunking strategy x retrieval method) combination. No LLM calls.

Run:  python -m eval.run_retrieval_eval
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.retrieval import Retriever, warmup  # noqa: E402

TESTSET = config.EVAL_DIR / "testset.jsonl"


def load_testset() -> list[dict]:
    with TESTSET.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def is_relevant(chunk: dict, q: dict) -> bool:
    if chunk["doc_id"] != q["gold_doc"]:
        return False
    arts = {a.strip() for a in str(chunk["article"]).split(",")}
    return bool(arts & {str(a) for a in q["gold_articles"]})


def main():
    qs = [q for q in load_testset() if q.get("type") != "unanswerable"]
    print(f"{len(qs)} answerable questions")
    warmup()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows, per_q = [], []
    for strategy in config.CHUNK_STRATEGIES:
        retr = Retriever(strategy)
        for method in config.RETRIEVAL_METHODS:
            ranks, lat = [], []
            for q in qs:
                hits, ms = retr.search(q["question"], method, 10)
                lat.append(ms)
                rank = next((h["rank"] for h in hits if is_relevant(h, q)), None)
                ranks.append(rank)
                per_q.append({"id": q["id"], "strategy": strategy, "method": method, "rank": rank,
                              "top1": f"{hits[0]['doc_id']} md.{hits[0]['article']}" if hits else ""})
            n = len(ranks)
            row = {
                "strategy": strategy, "method": method, "n": n,
                "recall@1": sum(r is not None and r <= 1 for r in ranks) / n,
                "recall@3": sum(r is not None and r <= 3 for r in ranks) / n,
                "recall@5": sum(r is not None and r <= 5 for r in ranks) / n,
                "mrr@10": sum(1 / r for r in ranks if r) / n,
                "latency_ms_median": statistics.median(lat),
                "latency_ms_p95": sorted(lat)[max(0, int(0.95 * n) - 1)],
            }
            rows.append(row)
            print(f"{strategy:8s} {method:14s} R@1={row['recall@1']:.3f} R@3={row['recall@3']:.3f} "
                  f"R@5={row['recall@5']:.3f} MRR={row['mrr@10']:.3f} med={row['latency_ms_median']:.0f}ms")

    (config.RESULTS_DIR / "retrieval_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (config.RESULTS_DIR / "retrieval_per_question.json").write_text(
        json.dumps(per_q, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["| Chunking | Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Median latency (ms) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['strategy']} | {r['method']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | "
                  f"{r['recall@5']:.3f} | {r['mrr@10']:.3f} | {r['latency_ms_median']:.0f} |")
    (config.RESULTS_DIR / "retrieval_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved to eval/results/")


if __name__ == "__main__":
    main()
