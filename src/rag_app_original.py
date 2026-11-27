"""İstinye Mevzuat Asistanı — Gradio app.

Run:  python app.py      (builds the chunks and the vector index on first run)
"""
from __future__ import annotations

import html

import gradio as gr

from src import config
from src.generate import answer_closed_book, answer_rag
from src.ingest import build_all
from src.retrieval import Retriever, build_index, index_exists, warmup


def ensure_index():
    if not all((config.PROCESSED_DIR / f"chunks_{s}.jsonl").exists() for s in config.CHUNK_STRATEGIES):
        print("Building chunks:", build_all())
    for s in config.CHUNK_STRATEGIES:
        if not index_exists(s):
            print(f"Building vector index for '{s}' ...", build_index(s))


ensure_index()
RETRIEVERS = {s: Retriever(s) for s in config.CHUNK_STRATEGIES}
warmup()

METHOD_CHOICES = [(config.METHOD_LABELS[m], m) for m in config.RETRIEVAL_METHODS]


def _source_card(i: int, c: dict, cited: bool) -> str:
    art = f"MADDE {c['article']}" if c["article"] not in ("", "0") else "Giriş"
    head = f" — {html.escape(c['heading'])}" if c.get("heading") else ""
    page = f" · s. {c['page']}" if c.get("page") else ""
    mark = " ✅ cevapta kullanıldı" if cited else ""
    body = html.escape(c["text"]).replace("\n", "<br>")
    return (f"<details {'open' if cited else ''}><summary><b>[{i}] {html.escape(c['title'])}</b> · "
            f"{art}{head}{page} · skor {c['score']:.3f}{mark}</summary>"
            f"<div style='font-size:0.9em;padding:6px 12px'>{body}</div></details>")


def ask(question: str, method: str, k: int, strategy: str):
    if not question or not question.strip():
        return "Lütfen bir soru yazın.", "", ""
    retr = RETRIEVERS[strategy]
    chunks, r_ms = retr.search(question.strip(), method, int(k))
    try:
        ans = answer_rag(question.strip(), chunks)
    except Exception as e:  # show API problems in the UI instead of crashing
        return f"⚠️ LLM hatası: {e}", "".join(_source_card(i, c, False) for i, c in enumerate(chunks, 1)), ""
    sources = "".join(_source_card(i, c, i in ans["cited"]) for i, c in enumerate(chunks, 1))
    total = r_ms + ans["latency_ms"]
    metrics = (f"| Ölçüm | Değer |\n|---|---|\n"
               f"| Retrieval ({config.METHOD_LABELS[method]}) | {r_ms:.0f} ms |\n"
               f"| LLM ({config.LLM_MODEL}) | {ans['latency_ms']:.0f} ms |\n"
               f"| Toplam | {total/1000:.2f} s |\n"
               f"| Token (girdi / çıktı) | {ans['input_tokens']} / {ans['output_tokens']} |\n"
               f"| Eşdeğer maliyet | ${ans['cost_usd']:.6f} |")
    return ans["text"], sources, metrics


def compare(question: str, strategy: str):
    if not question or not question.strip():
        return "Lütfen bir soru yazın."
    retr = RETRIEVERS[strategy]
    rows = ["| Yöntem | #1 | #2 | #3 | Süre |", "|---|---|---|---|---|"]
    for m in config.RETRIEVAL_METHODS:
        hits, ms = retr.search(question.strip(), m, 3)
        cells = [f"{h['title'][:35]}… md.{h['article']}" for h in hits]
        cells += [""] * (3 - len(cells))
        rows.append(f"| {config.METHOD_LABELS[m]} | " + " | ".join(cells) + f" | {ms:.0f} ms |")
    return "\n".join(rows)


def rag_vs_closed(question: str, strategy: str):
    if not question or not question.strip():
        return "Lütfen bir soru yazın.", ""
    chunks, _ = RETRIEVERS[strategy].search(question.strip(), "hybrid_rerank", config.TOP_K)
    try:
        closed = answer_closed_book(question.strip())["text"]
        rag = answer_rag(question.strip(), chunks)["text"]
    except Exception as e:
        return f"⚠️ LLM hatası: {e}", ""
    return f"#### Sadece LLM (kaynaksız)\n{closed}", f"#### RAG (Hybrid + Reranker)\n{rag}"


EXAMPLES = [
    "Bütünleme sınavına kimler girebilir?",
    "Kayıt dondurma başvurusu en geç ne zaman yapılabilir?",
    "Çift anadal programına başvurmak için AGNO en az kaç olmalı?",
    "Diplomamı kaybedersem ne yapmalıyım?",
    "Zorunlu stajı yurt dışında yapabilir miyim?",
    "Kampüste otopark ücreti ne kadar?",
]

with gr.Blocks(title="İstinye Mevzuat Asistanı") as demo:
    gr.Markdown("# 🎓 İstinye Mevzuat Asistanı\nYönetmelik ve yönergeler üzerinde kaynak gösteren "
                "soru-cevap (RAG). Cevaplar yalnızca yüklenen belgelere dayanır.")
    with gr.Row():
        strategy = gr.Radio(config.CHUNK_STRATEGIES, value=config.DEFAULT_STRATEGY,
                            label="Chunking", info="article = MADDE bazlı, fixed = sabit pencere")
    with gr.Tab("Soru sor"):
        q = gr.Textbox(label="Sorunuz", placeholder="Örn: Kaç dersten FF alırsam üst dönemden ders alamam?", lines=2)
        with gr.Row():
            method = gr.Dropdown(METHOD_CHOICES, value="hybrid_rerank", label="Retrieval yöntemi")
            k = gr.Slider(1, 10, value=config.TOP_K, step=1, label="Kaynak sayısı (top-k)")
        btn = gr.Button("Cevapla", variant="primary")
        gr.Examples(EXAMPLES, inputs=q)
        answer = gr.Markdown(label="Cevap")
        metrics = gr.Markdown()
        gr.Markdown("### Kaynak pasajlar")
        sources = gr.HTML()
        btn.click(ask, [q, method, k, strategy], [answer, sources, metrics])
        q.submit(ask, [q, method, k, strategy], [answer, sources, metrics])
    with gr.Tab("Yöntem karşılaştırma"):
        q2 = gr.Textbox(label="Soru", lines=2)
        with gr.Row():
            b2 = gr.Button("Retrieval yöntemlerini karşılaştır")
            b3 = gr.Button("RAG vs. RAG'sız LLM")
        table = gr.Markdown()
        with gr.Row():
            closed_out = gr.Markdown(label="Sadece LLM (kaynaksız)")
            rag_out = gr.Markdown(label="RAG (Hybrid + Reranker)")
        b2.click(compare, [q2, strategy], table)
        b3.click(rag_vs_closed, [q2, strategy], [closed_out, rag_out])

if __name__ == "__main__":
    demo.launch()
