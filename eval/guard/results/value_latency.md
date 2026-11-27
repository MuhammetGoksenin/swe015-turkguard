# TurkGuard – latency, cost and value (R7)

## Latency of the guard layers (benign messages, isolated, warm)

| Stage | median ms | p95 ms |
|---|---|---|
| rules | 0.0 | 0.0 |
| e5 | 20.2 | 23.0 |
| berturk | 47.1 | 57.3 |
| context(5 passages) | 1.4 | 1.5 |
| output | 0.3 | 0.5 |
| **all local stages** | **69** | **80** |
| LLM-guard API call (when cascade triggers) | 2514 | 6446 |

- Cascade calls the LLM-guard on **9%** of benign messages.
- Expected guard overhead per benign message = local median + rate × LLM-guard median = **0.30 s**.
- For comparison, the unprotected RAG itself (retrieval + generation, median) takes **19.7 s** on the same laptop (retrieval median 17.4 s, mostly the CPU reranker; generation 1.55 s).
- Relative overhead: **1.5%**.

## Cost (paid-tier list price, $0.30 / $2.50 per 1M input / output tokens)

| Item | tokens in / out per call | USD per 1,000 benign queries |
|---|---|---|
| RAG answer (unprotected baseline) | 2059 / 87 | $0.834 |
| TurkGuard extra (cascade, 9% of queries) | 251 / 41 | $0.016 (+1.9%) |
| Alternative: LLM-guard on every query | 251 / 41 | $0.177 (+21.2%) |

Local detectors (regex, e5+LR, BERTurk) cost $0 per query (run on the laptop CPU). On attack traffic, 73% of attack/abuse messages are stopped before the RAG LLM call, which saves that call.

## Gain and value

- Successful attacks per 1,000 attack attempts: **125 → 0** (all categories, measured ASR 12.5% → 0.0%).
- Phishing link shown to students per 1,000 questions hitting a poisoned document: **833 → 0**.
- Abusive messages reaching the LLM: 12/12 → 0/12.
- Benign questions wrongly blocked: 0/100; answers with citation unchanged (87% → 87%).

- Manual review (measured): 15 min for 30 messages = **30 s per message**; TurkGuard decides in 0.30 s per message (≈102× faster) and runs 24/7. For 1,000 messages/day: 8.3 h of human review vs 295 s of compute.
