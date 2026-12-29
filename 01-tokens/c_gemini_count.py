import os

import tiktoken
from dotenv import load_dotenv
from google import genai

load_dotenv()  # walks up from this file's folder, so it finds ~/ai-concepts/.env

# Which name holds the key depends on your .env; try both, and never print it.
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL = os.environ["LLM_MODEL"]

client = genai.Client(api_key=API_KEY)
enc = tiktoken.get_encoding("cl100k_base")

SAMPLES = {
    "English":  "Good morning, how are you today?",
    "Spanish":  "Buenos días, ¿cómo estás hoy?",
    "Yoruba":   "Ẹ kú àárọ̀, báwo ni o ṣe wà lónìí?",
    "Japanese": "おはようございます、今日はお元気ですか？",
}

print(f"model: {MODEL}")
print(f"{'language':<10} {'tiktoken':>8} {'gemini':>6}")
for name, text in SAMPLES.items():
    tik = len(enc.encode(text))
    gem = client.models.count_tokens(model=MODEL, contents=text).total_tokens
    print(f"{name:<10} {tik:>8} {gem:>6}")