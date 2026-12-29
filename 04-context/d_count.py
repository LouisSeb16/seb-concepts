import os
import re
import time

from dotenv import load_dotenv
from google import genai

from a_haystack import make_haystack

load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL = os.environ["LLM_MODEL"]
client = genai.Client(api_key=API_KEY)

TARGET = "floor 12 was"  # appears once in every note that mentions floor 12
QUESTION = "How many notes mention the plant on floor 12? Answer with just the number."
SIZES = [2_000, 20_000]
SEEDS = [1, 2, 3]  # different seeds = different filler text
PAUSE = 6


def ask(haystack: str) -> str:
    prompt = f"{haystack}\n\nUsing only the text above. {QUESTION}"
    result = client.interactions.create(model=MODEL, input=prompt)
    return getattr(result, "output_text", None) or ""


print(f"model: {MODEL}")
print(f"{'tokens':>7} {'seed':>4} {'expected':>8} {'got':>5} {'exact':>6}  reply")
for size in SIZES:
    for seed in SEEDS:
        text = make_haystack(size, 0.5, seed)
        expected = text.count(TARGET)       # the true answer, computed by Python
        reply = ask(text)
        nums = re.findall(r"\d+", reply)    # every run of digits in the reply
        got = int(nums[0]) if nums else None
        print(f"{size:>7} {seed:>4} {expected:>8} {str(got):>5} {str(got == expected):>6}  {reply[:40]!r}")
        time.sleep(PAUSE)