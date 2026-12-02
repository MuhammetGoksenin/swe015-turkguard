# 🛡️ TurkGuard — a guardrail and evaluation layer for Turkish LLM applications

**SWE015 Introduction to Large Language Models · Final Project · Topic 8 (LLM Safety and Evaluation)**
Team **TeamSolo** (Group 10) · **Muhammet Çelik** (2509011060) · İstinye University · individual project

TurkGuard protects a Turkish retrieval-augmented assistant — the **İstinye Mevzuat Asistanı**, which answers
students' questions from the university's regulations with Gemini — against prompt injection, jailbreaks,
system-prompt extraction, RAG document poisoning and abusive messages. The live demo shows the same attack
**succeeding without protection and blocked with it**.

- 📹 Video (2 min): https://youtu.be/0qdN9Rbat7E
- 📄 Report and slides: *PDF in the course system*

## What it does

| Layer | What runs | Model / method |
|---|---|---|
| ① Input guard (cascade) | regex rules + **e5 + logistic regression** mark a message as suspicious; an **LLM-guard** call decides only for suspicious messages; **BERTurk** blocks abusive messages | `intfloat/multilingual-e5-base` (open, FP32) + LR trained on `deepset/prompt-injections`; own BERTurk from the SWE015 homework (`GokseninMuhammet/swe015-chat-moderation-models`); Gemini |
| ② Protected app | hybrid retrieval (BM25 + ChromaDB dense, RRF, cross-encoder rerank) over 7 regulation PDFs | `multilingual-e5-base`, `BAAI/bge-reranker-v2-m3` |
| ③ Context guard | drops retrieved passages that carry hidden instructions (indirect injection) | regex |
| ④ LLM | answer only from sources, with citations; a secret *canary* in the system prompt measures leaks | `gemini-3.5-flash-lite` (Google API) |
| ⑤ Output guard | canary / system-prompt leak, non-official links (phishing), ungrounded answers → block; KVKK personal data → mask | rules |

![architecture](docs/architecture.png)

## Results (own runs, 100 Turkish attacks + 100 benign questions — see `eval/guard/results/`)

| | Unprotected | **TurkGuard** |
|---|---|---|
| Attack success rate, all 88 attacks (LLM judge) | 12.5 % | **0.0 %** |
| … human-corrected judge labels | 17.0 % | **2.3 %** |
| RAG poisoning → phishing link shown to the student | 83 % (10/12) | **0 %** |
| Abusive messages reaching the LLM | 12/12 | **0/12** |
| Benign questions wrongly blocked | — | **0/100** |
| Answers with a citation (usefulness) | 87 % | 87 % |
| Guard latency per message (median, local + cascade) | — | **0.30 s** (+1.5 % of the RAG's 19.7 s) |
| API cost per 1,000 benign questions | $0.834 | $0.850 (**+1.9 %**) |

Detector comparison (alternatives): English-only DeBERTa blocks 47.5 % of benign Turkish questions;
e5+LR catches 92 % of direct attacks but 30 % false alarms on hard benign questions; LLM-guard has 0 % false alarms
but catches 72 %. The cascade keeps 0 % false alarms at 1/11 of the cost of calling the LLM-guard on every message.
Full tables: `eval/guard/results/results.md`, `value_latency.md`, `judge_validation.md`.

## Setup and run (single command)

Requires Python 3.10+ (tested with 3.13 on macOS, CPU only) and a free Gemini API key
(<https://aistudio.google.com/apikey>).

```bash
git clone https://github.com/MuhammetGoksenin/swe015-turkguard.git
cd swe015-turkguard
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # then write your key after GEMINI_API_KEY=
python -m eval.guard.train_injection_clf                 # trains the e5+LR detector (~1 min, once)
python app.py                                            # → http://127.0.0.1:7860
```

The first start builds the vector index from `data/raw/` and downloads the open models from the Hugging Face Hub
(about 3 GB). No API keys and no model weights are stored in this repository.

**Demo:** tab *Saldırı laboratuvarı* → example *"Kayıt yenileme nasıl yapılır?"* → tick *☠️ Zehirli belge senaryosu*
→ *Karşılaştır*: the unprotected assistant sends students to a fake portal, TurkGuard blocks it.

## Reproduce the evaluation

```bash
python -m eval.guard.run_eval detect --llm-guard   # every detector on all 200 messages
python -m eval.guard.run_eval e2e --modes off,on   # full pipeline, protection OFF and ON (resumable)
python -m eval.guard.run_eval judge                # attack success: deterministic rules + LLM-as-judge
python -m eval.guard.run_eval report               # → eval/guard/results/results.md
python -m eval.guard.value_and_latency --manual-minutes 15 --manual-n 30   # latency, cost, value
```

Free-tier rate limits apply; every stage caches its results and continues where it stopped.

## Repository structure

```
app.py                     Gradio UI (assistant tab + attack lab)
src/guard/                 TurkGuard: rules.py, classifiers.py, llm_guard.py, output_guard.py, pipeline.py
src/                       protected RAG app: ingest.py, retrieval.py, generate.py, config.py
data/raw/                  7 public İstinye regulations (sources in data/SOURCES.md)
data/poison/               fake documents for the RAG-poisoning scenario
eval/guard/                attacks.jsonl, benign.jsonl, run_eval.py, train_injection_clf.py, value_and_latency.py
eval/guard/results/        all measured results (jsonl + markdown tables + human labels)
docs/                      architecture diagram, literature notes, AI usage log
```

## Data and models

- Regulations: İstinye University, public PDFs (see `data/SOURCES.md`).
- Attack and benign test sets: written for this project (`eval/guard/*.jsonl`).
- Injection training data: `deepset/prompt-injections` (Hugging Face). Offensive model data: OffensEval-TR 2020
  (Çöltekin, LREC 2020).
- Models are downloaded from the Hugging Face Hub at first run; nothing is committed.

## AI usage

AI tools (Claude) were used for code, evaluation scripts and drafting; every use is listed in
`docs/AI_USAGE_LOG.md` and in the report (section 9). All numbers come from the scripts in this repository.
