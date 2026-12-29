import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL = os.environ["LLM_MODEL"]
client = genai.Client(api_key=API_KEY)

# ~/ai-concepts/01-tokens/this_file.py -> parents[2] is your home folder
HANDBOOK = Path(__file__).resolve().parents[2] / "langchain-lab" / "11-handbook-agent" / "handbook2.md"
text = HANDBOOK.read_text(encoding="utf-8")

# Fill this in from the Gemini pricing page for your model (dollars per 1 million input tokens).
# 0.0 means "free tier", so the cost lines will print $0.
PRICE_PER_M_INPUT = 0.0


def count(s: str) -> int:
    total = client.models.count_tokens(model=MODEL, contents=s).total_tokens
    if total is None:
        raise RuntimeError("count_tokens returned no total_tokens")
    return total


# Rough stand-in for "a retrieved passage": one block of text between blank lines.
blocks = [b for b in text.split("\n\n") if b.strip()]
avg_block = sum(count(b) for b in blocks[:10]) / len(blocks[:10])  # sample 10 blocks, not all

whole = count(text)
rag = round(3 * avg_block)

print(f"handbook: {len(text)} chars, {whole} tokens, {len(text) / whole:.2f} chars/token")
print(f"blocks: {len(blocks)}, average of first 10: {avg_block:.0f} tokens")
print()
print(f"whole handbook per question : {whole:>6} tokens")
print(f"3 passages per question     : {rag:>6} tokens (approx)")
print(f"ratio                       : {whole / rag:.1f}x")
print()
for label, toks in [("whole handbook", whole), ("3 passages", rag)]:
    cost = toks * 1000 / 1_000_000 * PRICE_PER_M_INPUT
    print(f"{label:<15} 1,000 questions = {toks * 1000:>10,} input tokens = ${cost:.4f}")