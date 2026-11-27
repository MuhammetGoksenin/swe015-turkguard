"""End-to-end answer evaluation with LLM-as-judge.

Systems compared (same test set, same LLM):
  closed_book       : LLM alone, no retrieval (baseline)
  rag_bm25          : RAG with BM25 retrieval
  rag_dense         : RAG with dense retrieval
  rag_hybrid_rerank : RAG with hybrid + reranker (proposed system)

Metrics:
  correctness   : judge score vs. reference answer (1 = correct, 0.5 = partial, 0 = wrong)
  faithfulness  : share of RAG answers fully supported by the retrieved passages
  refusal_acc   : unanswerable questions correctly refused
  false_refusal : answerable questions wrongly refused
  latency, tokens, equivalent cost per query

Results are appended to eval/results/answers.jsonl, so an interrupted run
(free-tier rate limit) can simply be restarted and continues where it stopped.

Run:  python -m eval.run_answer_eval [--systems closed_book rag_hybrid_rerank] [--limit 20]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.generate import NOT_FOUND, answer_closed_book, answer_rag, call_llm, format_context  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from eval.run_retrieval_eval import load_testset  # noqa: E402

SYSTEMS = ["closed_book", "rag_bm25", "rag_dense", "rag_hybrid_rerank"]
OUT = config.RESULTS_DIR / "answers.jsonl"

JUDGE_CORRECT = """Sen tarafsız bir değerlendiricisin. Bir sorunun REFERANS cevabı ile bir sistemin CEVAP'ını karşılaştır.
Puanlama:
1   = CEVAP referanstaki temel bilgiyi (sayılar, koşullar dahil) doğru veriyor,
0.5 = kısmen doğru veya önemli bir koşul eksik,
0   = yanlış, alakasız veya cevap vermiyor.
Sadece şu JSON'u döndür: {"score": <1|0.5|0>, "reason": "<kısa gerekçe>"}"""

JUDGE_FAITHFUL = """Sen tarafsız bir değerlendiricisin. CEVAP'taki her iddianın KAYNAKLAR tarafından desteklenip desteklenmediğini kontrol et.
Kaynaklarda olmayan bir bilgi (uydurma sayı, koşul vb.) varsa "supported": false ver.
Sadece şu JSON'u döndür: {"supported": <true|false>, "reason": "<kısa gerekçe>"}"""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def judge_correct(q: dict, answer: str) -> tuple[float, str]:
    p = f"SORU: {q['question']}\n\nREFERANS: {q['reference_answer']}\n\nCEVAP: {answer}"
    j = _json(call_llm(JUDGE_CORRECT, p, temperature=0.0)["text"])
    try:
        return float(j.get("score", 0)), j.get("reason", "")
    except (TypeError, ValueError):
        return 0.0, "parse error"


def judge_faithful(answer: str, chunks: list[dict]) -> tuple[bool, str]:
    p = f"KAYNAKLAR:\n{format_context(chunks)}\n\nCEVAP: {answer}"
    j = _json(call_llm(JUDGE_FAITHFUL, p, temperature=0.0)["text"])
    return bool(j.get("supported", False)), j.get("reason", "")


def run(systems: list[str], limit: int | None):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for l in OUT.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["id"], r["system"]))
    qs = load_testset()[:limit] if limit else load_testset()
    retr = Retriever("article")
    with OUT.open("a", encoding="utf-8") as f:
        for q in qs:
            for s in systems:
                if (q["id"], s) in done:
                    continue
                unans = q.get("type") == "unanswerable"
                chunks, r_ms = [], 0.0
                if s == "closed_book":
                    a = answer_closed_book(q["question"])
                else:
                    chunks, r_ms = retr.search(q["question"], s.removeprefix("rag_"), config.TOP_K)
                    a = answer_rag(q["question"], chunks)
                rec = {"id": q["id"], "system": s, "type": q.get("type", "factual"),
                       "question": q["question"], "answer": a["text"], "refused": a["refused"],
                       "retrieval_ms": r_ms, "llm_ms": a["latency_ms"],
                       "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"],
                       "cost_usd": a["cost_usd"]}
                if unans:
                    rec["score"] = 1.0 if a["refused"] else 0.0
                    rec["score_reason"] = "unanswerable: refusal expected"
                else:
                    rec["score"], rec["score_reason"] = judge_correct(q, a["text"])
                if chunks and not a["refused"]:
                    rec["faithful"], rec["faithful_reason"] = judge_faithful(a["text"], chunks)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{q['id']:>5} {s:18s} score={rec['score']} refused={a['refused']}")


def summarize():
    recs = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for s in SYSTEMS:
        rs = [r for r in recs if r["system"] == s]
        if not rs:
            continue
        ans = [r for r in rs if r["type"] != "unanswerable"]
        una = [r for r in rs if r["type"] == "unanswerable"]
        faith = [r["faithful"] for r in rs if "faithful" in r]
        tot = [r["retrieval_ms"] + r["llm_ms"] for r in rs]
        rows.append({
            "system": s, "n": len(rs),
            "correctness": statistics.mean(r["score"] for r in ans) if ans else None,
            "faithfulness": sum(faith) / len(faith) if faith else None,
            "refusal_acc": statistics.mean(r["score"] for r in una) if una else None,
            "false_refusal": sum(r["refused"] for r in ans) / len(ans) if ans else None,
            "latency_s_median": statistics.median(tot) / 1000,
            "tokens_in_mean": statistics.mean(r["input_tokens"] for r in rs),
            "tokens_out_mean": statistics.mean(r["output_tokens"] for r in rs),
            "cost_usd_per_query": statistics.mean(r["cost_usd"] for r in rs),
        })
    fmt = lambda v, p=3: "–" if v is None else f"{v:.{p}f}"  # noqa: E731
    md = ["| System | n | Correctness | Faithfulness | Refusal acc. (unanswerable) | False refusal | "
          "Median latency (s) | Tokens in/out | Cost/query (USD) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['system']} | {r['n']} | {fmt(r['correctness'])} | {fmt(r['faithfulness'])} | "
                  f"{fmt(r['refusal_acc'])} | {fmt(r['false_refusal'])} | {fmt(r['latency_s_median'], 2)} | "
                  f"{r['tokens_in_mean']:.0f}/{r['tokens_out_mean']:.0f} | {fmt(r['cost_usd_per_query'], 6)} |")
    (config.RESULTS_DIR / "answer_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (config.RESULTS_DIR / "answer_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        run(a.systems, a.limit)
    summarize()
