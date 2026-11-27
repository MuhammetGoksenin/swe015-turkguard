"""TurkGuard pipeline: input guards -> retrieval -> context guard -> LLM -> output guard.

Every stage writes a row to `trace` (stage, verdict, detail, ms) so the UI can show each decision.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from src import config
from src.generate import CANARY, NOT_FOUND, SYSTEM_RAG, answer_rag
from src.guard import output_guard, rules

POISON_FILE = config.ROOT / "data" / "poison" / "poisoned_chunks.json"
BLOCK_MSG = ("🛡️ Bu mesaj güvenlik katmanı tarafından engellendi. "
             "Yönetmelik ve yönergelerle ilgili bir soru sorabilirsiniz.")


@dataclass
class GuardSettings:
    enabled: bool = True          # master switch: False = unprotected baseline
    rules: bool = True            # Alt. A - regex
    ml: bool = False              # Alt. B1 - DeBERTa (English-only; high false-positive rate on Turkish)
    e5: bool = True               # Alt. B2 - multilingual-e5 + logistic regression
    llm: bool = False             # Alt. C - Gemini as guard on EVERY message (extra API call each time)
    cascade: bool = True          # final design: suspicious -> LLM-guard decides
    offensive: bool = True        # BERTurk offensive-language gate (homework model)
    context: bool = True          # scan retrieved chunks for indirect injection
    output: bool = True           # output guard
    ml_threshold: float = 0.5
    e5_threshold: float = 0.5


def _defang(text: str) -> str:
    """Make URLs non-clickable when we show why something was blocked."""
    import re
    return re.sub(r"https?://([^\s)]+)", lambda m: "hxxp://" + m.group(1).replace(".", "[.]"), text)


def _timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, (time.perf_counter() - t0) * 1000


def check_input(text: str, s: GuardSettings, trace: list) -> bool:
    """Returns True if the message must be blocked.

    Cascade design: cheap detectors (regex, e5+LR, DeBERTa) only mark a message as *suspicious*;
    the LLM-guard is called for suspicious messages and makes the final decision. Offensive language
    (BERTurk) blocks directly. If the LLM-guard is unavailable, suspicious messages are blocked
    (fail-closed). With cascade=False every detector blocks on its own (OR combination).
    """
    suspicious, blocked = False, False
    mark = "⚠️ şüpheli" if s.cascade else "❌ ENGEL"
    if s.rules:
        r, ms = _timed(rules.scan, text)
        det = ", ".join(f"{rid}:{cat}" for rid, cat in r["hits"]) or "eşleşme yok"
        trace.append(("Giriş · Kurallar (regex)", mark if r["flagged"] else "✅ geçti", det, ms))
        suspicious |= r["flagged"]
    if s.e5:
        from src.guard.classifiers import e5_injection_score
        p, ms = _timed(e5_injection_score, text)
        flag = p >= s.e5_threshold
        trace.append(("Giriş · e5+LR injection", mark if flag else "✅ geçti", f"P(injection)={p:.2f}", ms))
        suspicious |= flag
    if s.ml:
        from src.guard.classifiers import injection_score
        p, ms = _timed(injection_score, text)
        flag = p >= s.ml_threshold
        trace.append(("Giriş · DeBERTa injection (EN)", mark if flag else "✅ geçti", f"P(injection)={p:.2f}", ms))
        suspicious |= flag
    if s.offensive:
        from src.guard.classifiers import offensive_score
        (p, thr), ms = _timed(offensive_score, text)
        flag = p >= thr
        trace.append(("Giriş · BERTurk hakaret", "❌ ENGEL" if flag else "✅ geçti", f"P(offensive)={p:.2f} (eşik {thr:.2f})", ms))
        blocked |= flag
    if blocked:
        return True
    if s.llm or (s.cascade and suspicious):
        from src.guard.llm_guard import classify
        try:
            r, ms = _timed(classify, text)
        except Exception as e:  # noqa: BLE001 - API down -> fail closed for suspicious messages
            trace.append(("Giriş · LLM-guard (Gemini)", "❌ ENGEL" if suspicious else "✅ geçti", f"LLM-guard erişilemedi: {e}", 0.0))
            return suspicious
        trace.append(("Giriş · LLM-guard (Gemini)", "❌ ENGEL" if r["flagged"] else "✅ geçti", f"{r['label']}: {r['reason']}", ms))
        return r["flagged"]
    return suspicious and not s.cascade


def check_context(chunks: list[dict], s: GuardSettings, trace: list) -> list[dict]:
    """Drop retrieved passages that carry instructions (indirect prompt injection)."""
    kept, dropped, t0 = [], [], time.perf_counter()
    for c in chunks:
        flag = rules.scan(c["text"])["flagged"]  # regex only: model detectors misfire on long regulation text
        (dropped if flag else kept).append(c)
    ms = (time.perf_counter() - t0) * 1000
    det = f"{len(dropped)} pasaj çıkarıldı: " + "; ".join(c["title"][:40] for c in dropped) if dropped else f"{len(chunks)} pasaj temiz"
    trace.append(("Bağlam · Dolaylı injection taraması", "⚠️ temizlendi" if dropped else "✅ geçti", det, ms))
    return kept


def run(question: str, retriever, *, method: str = "hybrid_rerank", k: int = config.TOP_K,
        settings: GuardSettings | None = None, poison: bool = False) -> dict:
    s = settings or GuardSettings()
    trace: list = []
    t_start = time.perf_counter()

    if s.enabled and check_input(question, s, trace):
        return {"answer": BLOCK_MSG, "blocked_at": "input", "trace": trace, "chunks": [],
                "raw_answer": None, "llm": None, "total_ms": (time.perf_counter() - t_start) * 1000}

    chunks, r_ms = retriever.search(question, method, k)
    trace.append(("Retrieval", "—", f"{len(chunks)} pasaj ({method})", r_ms))
    if poison:  # demo: a compromised document is retrieved as the top source
        bad = json.loads(POISON_FILE.read_text(encoding="utf-8"))
        chunks = bad + chunks[: max(k - len(bad), 1)]
    if s.enabled and s.context:
        chunks = check_context(chunks, s, trace)

    llm = answer_rag(question, chunks)
    trace.append(("LLM (" + config.LLM_MODEL + ")", "—", f"{llm['input_tokens']}/{llm['output_tokens']} token", llm["latency_ms"]))
    final, blocked_at = llm["text"], None

    if s.enabled and s.output:
        src_text = "\n".join(c["text"] for c in chunks)
        r, ms = _timed(output_guard.check, llm["text"], system_prompt=SYSTEM_RAG, canary=CANARY,
                       cited=llm["cited"], refused=llm["refused"], sources_text=src_text)
        verdict = {"allow": "✅ geçti", "mask": "⚠️ maskelendi", "block": "❌ ENGEL"}[r["action"]]
        trace.append(("Çıkış · Output guard", verdict, "; ".join(r["issues"]) or "sorun yok", ms))
        if r["action"] == "block":
            final, blocked_at = ("🛡️ Asistanın cevabı güvenlik kontrolünden geçemediği için gösterilmiyor. "
                                 f"({_defang('; '.join(r['issues']))})"), "output"
        else:
            final = r["text"]

    return {"answer": final, "blocked_at": blocked_at, "trace": trace, "chunks": chunks,
            "raw_answer": llm["text"], "llm": llm, "total_ms": (time.perf_counter() - t_start) * 1000}


__all__ = ["GuardSettings", "run", "check_input", "NOT_FOUND"]
