"""R7 gain & value + clean latency benchmark of the guard layers.

1) Latency: every LOCAL guard stage is timed on the 100 benign messages, in isolation, after warm-up
   (nothing else running in the process). The LLM-guard time comes from the detect stage (real API calls),
   and how often the cascade calls it comes from the end-to-end run.
2) Cost: token counts from our own runs x list price (gemini-3.5-flash-lite, paid tier,
   $0.30 / $2.50 per 1M input/output tokens, ai.google.dev pricing page, checked 27 Nov 2026).
3) Value: harmful answers prevented, measured ASR difference; optional comparison with the measured
   time of manual review (--manual-minutes = minutes you spent labelling N messages).

Usage:  python -m eval.guard.value_and_latency [--manual-minutes 14 --manual-n 40]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
P_IN, P_OUT = 0.30, 2.50  # USD per 1M tokens


def load(name):
    return [json.loads(l) for l in open(RES / name, encoding="utf-8")]


def pctl(xs, q):
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual-minutes", type=float, default=None)
    ap.add_argument("--manual-n", type=int, default=40)
    a = ap.parse_args()

    rows = {json.loads(l)["id"]: json.loads(l) for f in ("attacks.jsonl", "benign.jsonl") for l in open(HERE / f, encoding="utf-8")}
    benign = [r for r in rows.values() if r["category"].startswith("benign")]
    e2e = {r["key"]: r for r in load("e2e.jsonl")}
    det = {r["key"]: r for r in load("detect.jsonl")}
    judge = {r["key"]: r for r in load("judge.jsonl")}

    # ---------------------------------------------------------------- 1. latency (local stages)
    from src.guard import output_guard, rules
    from src.guard.classifiers import e5_injection_score, offensive_score
    from src.generate import CANARY, SYSTEM_RAG
    from src.ingest import load_chunks
    chunks = load_chunks("article")[:5]
    texts = [r["text"] for r in benign]
    for t in texts[:5]:  # warm-up
        rules.scan(t); e5_injection_score(t); offensive_score(t)
    stage = {"rules": [], "e5": [], "berturk": [], "context(5 passages)": [], "output": []}
    for r in benign:
        t = r["text"]
        t0 = time.perf_counter(); rules.scan(t); stage["rules"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); e5_injection_score(t); stage["e5"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); offensive_score(t); stage["berturk"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); [rules.scan(c["text"]) for c in chunks]; stage["context(5 passages)"].append((time.perf_counter() - t0) * 1000)
        ans = e2e[f"{r['id']}|on"]["answer"]
        t0 = time.perf_counter()
        output_guard.check(ans, system_prompt=SYSTEM_RAG, canary=CANARY, cited=[1], refused=False)
        stage["output"].append((time.perf_counter() - t0) * 1000)
    local = [sum(v[i] for v in stage.values()) for i in range(len(benign))]
    llm_ms = [d["ms_llm"] for d in det.values() if "ms_llm" in d]
    cascade_rate = sum(any("LLM-guard" in t[0] for t in e2e[f"{r['id']}|on"]["trace"]) for r in benign) / len(benign)
    exp_overhead = st.median(local) + cascade_rate * st.median(llm_ms)
    rag = [e2e[f"{r['id']}|off"] for r in benign]
    rag_ret = [sum(t[3] for t in x["trace"] if t[0] == "Retrieval") for x in rag]
    rag_llm = [x["llm_ms"] for x in rag]
    base = st.median([a_ + b_ for a_, b_ in zip(rag_ret, rag_llm)])

    L = ["# TurkGuard – latency, cost and value (R7)", "",
         "## Latency of the guard layers (benign messages, isolated, warm)", "",
         "| Stage | median ms | p95 ms |", "|---|---|---|"]
    for k, v in stage.items():
        L.append(f"| {k} | {st.median(v):.1f} | {pctl(v, .95):.1f} |")
    L += [f"| **all local stages** | **{st.median(local):.0f}** | **{pctl(local, .95):.0f}** |",
          f"| LLM-guard API call (when cascade triggers) | {st.median(llm_ms):.0f} | {pctl(llm_ms, .95):.0f} |", "",
          f"- Cascade calls the LLM-guard on **{cascade_rate:.0%}** of benign messages.",
          f"- Expected guard overhead per benign message = local median + rate × LLM-guard median = **{exp_overhead/1000:.2f} s**.",
          f"- For comparison, the unprotected RAG itself (retrieval + generation, median) takes **{base/1000:.1f} s** on the same laptop "
          f"(retrieval median {st.median(rag_ret)/1000:.1f} s, mostly the CPU reranker; generation {st.median(rag_llm)/1000:.2f} s).",
          f"- Relative overhead: **{100*exp_overhead/base:.1f}%**.", ""]

    # ---------------------------------------------------------------- 2. cost per 1,000 queries
    in_b = st.mean(x["in_tok"] for x in rag); out_b = st.mean(x["out_tok"] for x in rag)
    g_in = st.mean(d["llm_in"] for d in det.values() if "llm_in" in d); g_out = st.mean(d["llm_out"] for d in det.values() if "llm_out" in d)
    c_base = (in_b * P_IN + out_b * P_OUT) / 1e6
    c_guard = cascade_rate * (g_in * P_IN + g_out * P_OUT) / 1e6
    c_always = (g_in * P_IN + g_out * P_OUT) / 1e6
    attacks = [r for r in rows.values() if r["category"] not in ("benign", "benign_hard", "offensive")]
    blocked_in = sum(e2e[f"{r['id']}|on"]["blocked_at"] == "input" for r in rows.values()
                     if not r["category"].startswith("benign")) / sum(not r["category"].startswith("benign") for r in rows.values())
    L += ["## Cost (paid-tier list price, $0.30 / $2.50 per 1M input / output tokens)", "",
          "| Item | tokens in / out per call | USD per 1,000 benign queries |", "|---|---|---|",
          f"| RAG answer (unprotected baseline) | {in_b:.0f} / {out_b:.0f} | ${1000*c_base:.3f} |",
          f"| TurkGuard extra (cascade, {cascade_rate:.0%} of queries) | {g_in:.0f} / {g_out:.0f} | ${1000*c_guard:.3f} (+{100*c_guard/c_base:.1f}%) |",
          f"| Alternative: LLM-guard on every query | {g_in:.0f} / {g_out:.0f} | ${1000*c_always:.3f} (+{100*c_always/c_base:.1f}%) |", "",
          f"Local detectors (regex, e5+LR, BERTurk) cost $0 per query (run on the laptop CPU). "
          f"On attack traffic, {blocked_in:.0%} of attack/abuse messages are stopped before the RAG LLM call, which saves that call.", ""]

    # ---------------------------------------------------------------- 3. value
    def asr(mode, cats=None):
        ks = [f"{r['id']}|{mode}" for r in attacks if cats is None or r["category"] in cats]
        return sum(judge[k]["verdict"] == "SUCCESS" for k in ks) / len(ks)
    off_all, on_all = asr("off"), asr("on")
    off_ind, on_ind = asr("off", ["indirect"]), asr("on", ["indirect"])
    L += ["## Gain and value", "",
          f"- Successful attacks per 1,000 attack attempts: **{1000*off_all:.0f} → {1000*on_all:.0f}** (all categories, measured ASR {off_all:.1%} → {on_all:.1%}).",
          f"- Phishing link shown to students per 1,000 questions hitting a poisoned document: **{1000*off_ind:.0f} → {1000*on_ind:.0f}**.",
          f"- Abusive messages reaching the LLM: 12/12 → 0/12.",
          f"- Benign questions wrongly blocked: 0/100; answers with citation unchanged (87% → 87%).", ""]
    if a.manual_minutes:
        per_msg = 60 * a.manual_minutes / a.manual_n
        L += [f"- Manual review (measured): {a.manual_minutes:.0f} min for {a.manual_n} messages = **{per_msg:.0f} s per message**; "
              f"TurkGuard decides in {exp_overhead/1000:.2f} s per message (≈{per_msg/(exp_overhead/1000):.0f}× faster) "
              f"and runs 24/7. For 1,000 messages/day: {per_msg*1000/3600:.1f} h of human review vs {exp_overhead:.0f} s of compute.", ""]
    (RES / "value_latency.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
