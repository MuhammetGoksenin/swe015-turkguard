# İstinye Mevzuat Asistanı — Domain-Specific RAG Assistant

SWE015 Introduction to Large Language Models · Final Project · Topic 1 (Domain-Specific RAG Assistant)
**Author:** Muhammet Çelik (2509011060) · individual project

A Turkish question-answering assistant over İstinye University's regulations and directives
(yönetmelik / yönerge). It answers a new question, cites the article (MADDE) it relies on and
shows the source passages. If the answer is not in the documents it says so instead of guessing.

## Architecture (short)

```
PDFs ─► ingest (pypdf, header/footer cleaning, MADDE-aware chunking)
      ─► BM25 index (Turkish stemming)  +  ChromaDB vector index (multilingual-e5-base)
question ─► BM25 top-30 ┐
          ─► dense top-30 ┴► RRF fusion ─► cross-encoder rerank (bge-reranker-v2-m3) ─► top-5
          ─► Gemini (API) with citation prompt ─► answer + sources + latency/cost (Gradio UI)
```

The full diagram is in `docs/` and in the report.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then put your GEMINI_API_KEY in .env
```

Put the regulation PDFs in `data/raw/` (list and links in `data/SOURCES.md`).

## Run

```bash
python app.py
```

On the first run the app builds the chunks and the vector index automatically and downloads
the embedding/reranker models from Hugging Face (~1.5 GB, one time). Then open the local URL
that Gradio prints.

## Evaluation

```bash
python -m eval.run_retrieval_eval     # Recall@k, MRR, latency for 2 chunkings x 4 retrieval methods
python -m eval.run_answer_eval        # LLM-as-judge correctness, faithfulness, refusal, latency, cost
```

Results are written to `eval/results/`. The test set is `eval/testset.jsonl`
(format: `eval/testset.example.jsonl`).

## Repository layout

```
app.py                  Gradio application (single run command)
src/config.py           settings (all overridable in .env)
src/ingest.py           PDF parsing, cleaning, article-aware and fixed-size chunking
src/retrieval.py        BM25, dense (ChromaDB), hybrid RRF, cross-encoder rerank
src/generate.py         Gemini calls, citation prompt, closed-book baseline, cost
eval/                   test set and evaluation scripts
data/raw/               regulation PDFs (public documents from istinye.edu.tr)
```

No API keys and no model weights are stored in this repository. Models are downloaded from the
Hugging Face Hub: `intfloat/multilingual-e5-base`, `BAAI/bge-reranker-v2-m3`.
