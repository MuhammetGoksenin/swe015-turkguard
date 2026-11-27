"""PDF -> clean text -> chunks.

Two chunking strategies are produced so they can be compared:
  * article : one chunk per "MADDE n" (long articles split at paragraph
              boundaries "(1)", "(2)" ...). Keeps legal structure intact.
  * fixed   : sliding character window (baseline).

Usage:  python -m src.ingest
Output: data/processed/chunks_<strategy>.jsonl
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

from src import config

ARTICLE_RE = re.compile(r"^\s*((?:GEÇİCİ|Geçici)\s+)?(?:MADDE|Madde)\s+(\d+)(?:\s(\d)(?=\s*[-–—]))?\s*[-–—:]?", re.M)


def _art_no(m: re.Match) -> str:
    return ("G" if m.group(1) else "") + m.group(2) + (m.group(3) or "")
SECTION_RE = re.compile(r"^\s*([A-ZÇĞİÖŞÜ]+\s+BÖLÜM)\s*$", re.M)
PARAGRAPH_RE = re.compile(r"(?=\(\d+\)\s)")
NOISE_RES = [
    re.compile(r"mailto:|https?://|www\.", re.I),
    re.compile(r"^\s*(T|F|K|W|M)[:.]\s"),
    re.compile(r"SENATO TOPLANTISI|TOPLANTI TARİHİ|TOPLANTI SAAT|OTURUM NO"),
    re.compile(r"^\s*\d{1,3}\s*$"),  # bare page numbers
    re.compile(r"^\s*Sayfa\s+\d+\s*/\s*\d+\s*$", re.I),
]


def _clean_pages(pages: list[str]) -> list[str]:
    """Remove repeated headers/footers and known noise lines."""
    line_counts: Counter[str] = Counter()
    for p in pages:
        for line in {l.strip() for l in p.splitlines() if l.strip()}:
            line_counts[line] += 1
    n = len(pages)
    repeated = {l for l, c in line_counts.items() if n >= 3 and c >= max(3, 0.5 * n)}

    cleaned = []
    for p in pages:
        keep = []
        for line in p.splitlines():
            s = line.strip()
            if not s or s in repeated:
                continue
            if any(r.search(s) for r in NOISE_RES):
                continue
            keep.append(s)
        cleaned.append("\n".join(keep))
    return cleaned


def _guess_title(text: str, fallback: str) -> str:
    """Join the upper-case title lines (e.g. 'DİPLOMA, ... İLİŞKİN' + 'YÖNERGE')."""
    lines = [l.strip() for l in text.splitlines()[:40] if l.strip()]
    for i, s in enumerate(lines):
        if ARTICLE_RE.match(s) or SECTION_RE.match(s):
            break
        up = s.upper()
        if s == up and any(k in up for k in ("YÖNETMELİ", "YÖNERGE", "ESASLAR")) and s != "İSTİNYE ÜNİVERSİTESİ":
            title = s
            # previous upper-case line(s) are the first half of a wrapped title
            j = i - 1
            while j >= 0 and lines[j] == lines[j].upper() and len(lines[j]) > 12 \
                    and "ÜNİVERSİTESİ" not in lines[j] and not re.search(r"\d", lines[j]):
                title = lines[j] + " " + title
                j -= 1
            return re.sub(r"\s+", " ", title)
    return fallback.replace("-", " ").replace("_", " ").strip()


def load_pdf(path: Path) -> dict:
    with pymupdf.open(str(path)) as pdf:
        pages = [pg.get_text() for pg in pdf]
    pages = _clean_pages(pages)
    # concatenate and remember page start offsets
    text, offsets = "", []
    for p in pages:
        offsets.append(len(text))
        text += p + "\n"
    title = _guess_title(text, path.stem)
    return {"doc_id": path.stem, "title": title, "text": text, "page_offsets": offsets,
            "n_pages": len(pages)}


def _page_of(offset: int, page_offsets: list[int]) -> int:
    page = 1
    for i, start in enumerate(page_offsets):
        if offset >= start:
            page = i + 1
    return page


def _normalize(s: str) -> str:
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"-\n(?=[a-zçğıöşü])", "", s)  # de-hyphenate
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def chunk_by_article(doc: dict) -> list[dict]:
    text, chunks = doc["text"], []
    matches = list(ARTICLE_RE.finditer(text))
    sections = [(m.start(), m.group(1)) for m in SECTION_RE.finditer(text)]

    def section_at(pos: int) -> str:
        cur = ""
        for start, name in sections:
            if start <= pos:
                cur = name
        return cur

    # preamble (text before first article: title, senate decision, etc.)
    if matches and matches[0].start() > 200:
        pre = _normalize(text[: matches[0].start()])
        if len(pre) > 100:
            chunks.append(_mk(doc, pre[: config.ARTICLE_MAX_CHARS], "0", "Giriş", "", 0, 0))

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        # a new "X BÖLÜM" (and its title line) belongs to the next article, not this one
        for s_start, _ in sections:
            if start < s_start < end:
                end = s_start
                break
        body = text[start:end]
        # heading = the short line just above "MADDE n" (e.g. "Amaç", "Devam zorunluluğu")
        prev_lines = text[max(0, start - 200):start].rstrip().splitlines()
        prev_lines = [l.strip() for l in prev_lines if l.strip()]
        heading = prev_lines[-1] if prev_lines else ""
        if heading and heading[0].islower() and len(prev_lines) > 1 and len(prev_lines[-2]) < 90 \
                and not prev_lines[-2].endswith((".", ",", ";", ":")):
            heading = prev_lines[-2] + " " + heading  # heading wrapped over two lines
        if len(heading) > 140 or ARTICLE_RE.match(heading) or heading.endswith((".", ",", ";")):
            heading = ""
        # heading line belongs to this article, remove it from the previous body
        if heading and chunks:
            prev = chunks[-1]["text"]
            flat = re.sub(r"\s+", " ", prev)
            if flat.endswith(heading):
                # drop the heading lines from the end of the previous chunk
                n_lines = 2 if heading.count(" ") and heading not in prev.splitlines()[-1] else 1
                chunks[-1]["text"] = "\n".join(prev.splitlines()[:-n_lines]).rstrip()

        art_no = _art_no(m)
        body = _normalize(body)
        prefix = f"{heading}\n" if heading else ""
        sec = section_at(start)
        if len(body) <= config.ARTICLE_MAX_CHARS:
            chunks.append(_mk(doc, prefix + body, art_no, heading, sec, start, 0))
        else:
            # split long article at paragraph "(n)" boundaries, then at line boundaries
            units = []
            for para in PARAGRAPH_RE.split(body):
                if len(para) <= config.ARTICLE_MAX_CHARS:
                    units.append(para)
                else:
                    units.extend(l + "\n" for l in para.split("\n"))
            parts, cur = [], ""
            for u in units:
                if len(cur) + len(u) > config.ARTICLE_MAX_CHARS and len(cur) > 200:
                    parts.append(cur)
                    cur = ""
                cur += u
            if cur:
                if parts and len(cur) < 200:
                    parts[-1] += cur
                else:
                    parts.append(cur)
            for j, part in enumerate(parts):
                head = prefix + (f"MADDE {art_no} (devam)\n" if j > 0 else "")
                chunks.append(_mk(doc, head + part.strip(), art_no, heading, sec, start, len(chunks)))
    if not matches:  # document without MADDE structure -> fall back to fixed
        return chunk_fixed(doc)
    return chunks


def chunk_fixed(doc: dict) -> list[dict]:
    text = doc["text"]
    size, ov = config.FIXED_CHUNK_CHARS, config.FIXED_CHUNK_OVERLAP
    # article spans, so each window knows which article(s) it overlaps (for evaluation)
    marks = list(ARTICLE_RE.finditer(text))
    spans = [(m.start(), marks[i + 1].start() if i + 1 < len(marks) else len(text),
              _art_no(m)) for i, m in enumerate(marks)]
    chunks = []
    for start in range(0, max(1, len(text)), size - ov):
        end = start + size
        piece = _normalize(text[start:end])
        if len(piece) < 50:
            continue
        arts = [a for s, e, a in spans if s < end and e > start]
        chunks.append(_mk(doc, piece, ",".join(dict.fromkeys(arts)), "", "", start, len(chunks)))
    return chunks


def _mk(doc, text, art_no, heading, section, offset, n) -> dict:
    return {
        "id": f"{doc['doc_id']}::{art_no or 'x'}::{n}::{offset}",
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "article": art_no,
        "heading": heading,
        "section": section,
        "page": _page_of(offset, doc["page_offsets"]),
        "text": text.strip(),
    }


def build_all() -> dict[str, int]:
    pdfs = sorted(config.RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.RAW_DIR}. Put the regulation PDFs there first.")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    docs = [load_pdf(p) for p in pdfs]
    stats = {}
    for strategy, fn in (("article", chunk_by_article), ("fixed", chunk_fixed)):
        all_chunks = []
        for d in docs:
            all_chunks.extend(fn(d))
        # ensure unique ids
        seen = Counter()
        for c in all_chunks:
            seen[c["id"]] += 1
            if seen[c["id"]] > 1:
                c["id"] += f"#{seen[c['id']]}"
        out = config.PROCESSED_DIR / f"chunks_{strategy}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for c in all_chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        stats[strategy] = len(all_chunks)
    with (config.PROCESSED_DIR / "documents.json").open("w", encoding="utf-8") as f:
        json.dump([{"doc_id": d["doc_id"], "title": d["title"], "n_pages": d["n_pages"],
                    "n_chars": len(d["text"])} for d in docs], f, ensure_ascii=False, indent=2)
    return stats


def load_chunks(strategy: str) -> list[dict]:
    path = config.PROCESSED_DIR / f"chunks_{strategy}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


if __name__ == "__main__":
    s = build_all()
    print("Chunks written:", s)
