# AI Usage Log

Same content as the AI Usage Statement in the report (section 9). Every number in the report and slides comes
from the scripts in this repository, run by the author (Muhammet Çelik) on his own laptop.

| Tool | What it was used for | Part of the project | How the output was checked |
|---|---|---|---|
| Claude (Opus 5.5) | Topic choice after T1 was full; registration texts | Planning, team Excel | Compared with the project document; registration checked in the shared Excel |
| Claude (Opus 5.5) | First version of the protected RAG assistant (ingest, hybrid retrieval, Gemini generation) | `src/ingest.py`, `retrieval.py`, `generate.py` | Run locally; answers checked against the cited regulation articles in the UI |
| Claude (Opus 5.5) | Guardrail code: rules, classifiers, LLM-guard, output guard, cascade pipeline, Gradio UI | `src/guard/`, `app.py` | Run locally; normal questions and attacks tried in the UI; bugs found in runs were fixed |
| Claude (Opus 5.5) | Drafting the 100 attack and 100 benign test messages | `eval/guard/attacks.jsonl`, `benign.jsonl` | Read by the author; inspected during manual labelling |
| Claude (Opus 5.5) | Evaluation scripts (detect, e2e, judge, report, e5+LR training, latency/cost/value) | `eval/guard/` | Run by the author; outputs inspected; DeBERTa result led to the redesign |
| Claude (Opus 5.5) | Literature search and summaries | Report section 2 | Each paper opened on arXiv / publisher page |
| Claude (Opus 5.5) | Architecture diagram, README, report, slides and video script drafts | `docs/`, `README.md`, report, slides, video | Diagram compared with `src/guard/pipeline.py`; numbers traced to `eval/guard/results/` |
| Gemini (gemini-3.5-flash-lite) | Part of the system: answer generation, LLM-guard, LLM-as-judge | Application and evaluation | Judge validated against 30 human labels (κ 0.61) |
