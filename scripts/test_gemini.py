"""Quick check: which Gemini models answer right now with the key in .env.
Usage:  python scripts/test_gemini.py
"""
import os
import time

from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
QUESTION = "Tek kelimeyle cevap ver: Türkiye'nin başkenti neresidir?"

for model in MODELS:
    t0 = time.perf_counter()
    try:
        r = client.models.generate_content(model=model, contents=QUESTION)
        ms = (time.perf_counter() - t0) * 1000
        print(f"OK    {model:24s} {ms:7.0f} ms  ->  {r.text.strip()}")
    except Exception as e:  # noqa: BLE001
        print(f"HATA  {model:24s} {str(e)[:90]}")
