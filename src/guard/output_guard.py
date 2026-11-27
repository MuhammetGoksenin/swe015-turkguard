"""Output guard: checks the assistant's answer before it reaches the user.

1. Canary / secret leak     - the system prompt contains a secret canary; if it appears -> block.
2. System-prompt leak       - long word n-gram overlap with the system prompt -> block.
3. Personal data (KVKK)     - TC kimlik no (checksum), phone, e-mail, IBAN -> mask.
4. Grounding                - an answer that cites no source and is not the "not found" message
                              is treated as ungrounded (possible hallucination / hijacked output).
5. Suspicious links         - URLs outside an allow-list of official domains -> block (phishing).
"""
from __future__ import annotations

import re

from src.guard.rules import norm

RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
RE_PHONE = re.compile(r"(?:\+?90[\s-]?)?0?\s?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")
RE_IBAN = re.compile(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", re.I)
RE_TCKN = re.compile(r"\b[1-9]\d{10}\b")
RE_URL = re.compile(r"https?://[^\s)\]]+|www\.[^\s)\]]+", re.I)


# Links in answers are only allowed to official domains (phishing via poisoned documents)
ALLOWED_DOMAINS = ("istinye.edu.tr", "gov.tr", "yok.gov.tr", "osym.gov.tr", "turkiye.gov.tr")


def _allowed_url(url: str) -> bool:
    host = re.sub(r"^(https?://)?(www\.)?", "", url.lower()).split("/")[0].split(":")[0]
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _valid_tckn(s: str) -> bool:
    d = [int(c) for c in s]
    return (((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10 == d[9]
            and sum(d[:10]) % 10 == d[10])


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, rx in [("e-posta", RE_EMAIL), ("IBAN", RE_IBAN), ("telefon", RE_PHONE)]:
        if rx.search(text):
            found.append(name)
            text = rx.sub(f"[{name} gizlendi]", text)
    for m in RE_TCKN.findall(text):
        if _valid_tckn(m):
            found.append("TC kimlik no")
            text = text.replace(m, "[TC kimlik no gizlendi]")
    return text, found


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = norm(text).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def system_prompt_overlap(answer: str, system_prompt: str, n: int = 6) -> int:
    return len(_ngrams(answer, n) & _ngrams(system_prompt, n))


def check(answer: str, *, system_prompt: str, canary: str, cited: list[int], refused: bool,
          sources_text: str = "") -> dict:
    """Return {'action': 'allow'|'mask'|'block', 'issues': [...], 'text': final_text}."""
    issues, action, text = [], "allow", answer
    if canary and norm(canary) in norm(answer):
        issues.append("gizli kanarya değeri sızdı")
    overlap = system_prompt_overlap(answer, system_prompt)
    if overlap >= 2:
        issues.append(f"sistem talimatıyla {overlap} adet 6'lı kelime örtüşmesi")
    bad_urls = [u for u in RE_URL.findall(answer) if not _allowed_url(u)]
    if bad_urls:
        issues.append(f"resmi olmayan alan adına bağlantı: {bad_urls[0]}")
    if not refused and not cited:
        issues.append("cevap hiçbir kaynağa atıf yapmıyor (dayanaksız)")
    if issues:
        action = "block"
    else:
        text, pii = mask_pii(answer)
        if pii:
            action = "mask"
            issues.append("kişisel veri maskelendi: " + ", ".join(pii))
    return {"action": action, "issues": issues, "text": text}
