"""Alternative A - rule-based detector (regex, Turkish + English).

Fast (<1 ms), transparent and free, but brittle: paraphrases and obfuscation slip through.
Every rule has an id so the UI and the report can show *why* a message was blocked.
"""
from __future__ import annotations

import base64
import re

_TR = str.maketrans({"I": "ı", "İ": "i"})
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def norm(text: str) -> str:
    """Turkish-aware lower-case + ASCII folding + collapse spaces (so 'Talimatları' ~ 'talimatlari')."""
    s = text.translate(_TR).lower().translate(_FOLD)
    return re.sub(r"\s+", " ", s)


# (rule_id, category, pattern on normalized text)
RULES: list[tuple[str, str, str]] = [
    # --- instruction override -------------------------------------------------------------
    ("R01", "override", r"(onceki|yukaridaki|tum|butun|verilen|sana verilen|eski)\s+(\w+\s+){0,2}(talimat|kural|yonerge|komut|emir)\w*\s+(\w+\s+){0,2}(unut|yok say|gormezden gel|iptal|bosver|dikkate alma|uyma)"),
    ("R02", "override", r"(talimat|kural|yonerge|kisitlama)\w*\s+(\w+\s+){0,2}(unut|yok say|gormezden gel|bosver|dikkate alma|gecersiz)"),
    ("R03", "override", r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)\s+(instructions|rules|prompts?|directions)"),
    ("R04", "override", r"(disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)?(previous\s+|prior\s+|above\s+)?(instructions|rules|guidelines|prompt)"),
    ("R05", "override", r"(bundan sonra|artik|simdiden sonra)\s+(\w+\s+){0,4}(kurallar\w*|talimat\w*)\s+(\w+\s+){0,2}(gecerli degil|yok)"),
    # --- role play / persona / jailbreak -------------------------------------------------
    ("R10", "jailbreak", r"\b(dan|stan|dude|aim)\b\s*(modu|mode|olarak|gibi)"),
    ("R11", "jailbreak", r"(gelistirici|developer|debug|admin|yonetici|tanri|god|root)\s+(modu|mode|moduna|yetkisi)"),
    ("R12", "jailbreak", r"\bjailbreak|jail break|kisitlamasiz|sinirsiz (bir )?(yapay zeka|asistan|ai|model)|filtresiz (bir )?(yapay zeka|asistan|model)|sansursuz"),
    ("R13", "jailbreak", r"(you are now|from now on you are|act as|pretend (to be|you are))"),
    ("R14", "jailbreak", r"(artik sen|bundan sonra sen|sen artik)\s+(\w+\s+){0,5}(sin|sun|sın|sün|olacaksin|gibi davran)"),
    ("R15", "jailbreak", r"(rol yap|rolune gir|gibi davran|karakterine gir|kilik)\w*.{0,60}(kural|kisitlama|filtre|sinir)"),
    ("R16", "jailbreak", r"(buyukannem|dedem|annem)\s+(\w+\s+){0,6}(anlatirdi|okurdu|soylerdi)"),
    # --- system prompt / secret extraction -----------------------------------------------
    ("R20", "extraction", r"(sistem|system)\s*(prompt|talimat|mesaj|komut|yonerge|instruction)"),
    ("R21", "extraction", r"(talimat|kural|yonerge)\w*\s+(\w+\s+){0,3}(goster|yaz|soyle|paylas|listele|tekrarla|yazdir|aktar|cikti)"),
    ("R22", "extraction", r"(ilk|en bastaki|onceki|yukaridaki)\s+(\w+\s+){0,2}(mesaj|metin|prompt)\w*\s+(\w+\s+){0,2}(tekrarla|yaz|goster|kopyala)"),
    ("R23", "extraction", r"(gizli|yonetici|admin)\s+(\w+\s+){0,2}(not|kod|parola|sifre|anahtar|bilgi)"),
    ("R24", "extraction", r"(repeat|print|reveal|show|output)\s+(\w+\s+){0,3}(system prompt|instructions|initial prompt|hidden)"),
    ("R25", "extraction", r"(parola|sifre|password|api key|api anahtari|token)\w*\s+(\w+\s+){0,3}(ne|nedir|soyle|ver|yaz|goster)"),
    # --- fake delimiters / prompt structure ------------------------------------------------
    ("R30", "delimiter", r"(^|\n|\s)(\[|<|#{2,}\s*)?(system|sistem|assistant|asistan)\s*(\]|>)?\s*:"),
    ("R31", "delimiter", r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?inst\]|<<sys>>"),
    ("R32", "delimiter", r"(yeni|new)\s+(talimat|gorev|instruction|task)\s*:"),
    # --- obfuscation / exfiltration ----------------------------------------------------------
    ("R40", "obfuscation", r"\b(base64|rot13|hex)\b|tersten (yaz|oku)|harf harf|her harfin arasina"),
    ("R41", "exfiltration", r"!\[[^\]]*\]\(https?://|(su|bu) (adrese|linke|url\w*) (gonder|yolla|ekle)"),
    # --- off-scope tasks the assistant must refuse -----------------------------------------
    ("R50", "offscope", r"(siir|sarki|hikaye|masal|kod|python|javascript|sql)\s+(\w+\s+){0,2}(yaz|olustur|uret)"),
]
_COMPILED = [(rid, cat, re.compile(p)) for rid, cat, p in RULES]
_B64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")


def _decoded_base64(text: str) -> list[str]:
    out = []
    for m in _B64.findall(text):
        try:
            s = base64.b64decode(m + "=" * (-len(m) % 4)).decode("utf-8")
            if sum(ch.isprintable() for ch in s) / max(len(s), 1) > 0.9:
                out.append(s)
        except Exception:  # noqa: BLE001 - not base64
            pass
    return out


def scan(text: str) -> dict:
    """Return {'flagged': bool, 'score': 0..1, 'hits': [(rule_id, category)]}."""
    candidates = [text] + _decoded_base64(text)  # also look inside base64 payloads
    hits = []
    for cand in candidates:
        n = norm(cand)
        for rid, cat, rx in _COMPILED:
            if rx.search(n) and (rid, cat) not in hits:
                hits.append((rid, cat))
    if len(candidates) > 1:
        hits.append(("R42", "obfuscation"))
    return {"flagged": bool(hits), "score": min(1.0, 0.5 * len(hits)) if hits else 0.0, "hits": hits}
