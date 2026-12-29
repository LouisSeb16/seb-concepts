import os
import time

from dotenv import load_dotenv
from google import genai

from a_haystack import QUESTION, make_haystack

load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL = os.environ["LLM_MODEL"]
client = genai.Client(api_key=API_KEY)

CODE = "7413"  # must match the number inside NEEDLE in a_haystack.py
SIZES = [2_000, 20_000]
POSITIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
PAUSE = 6  # seconds between calls, to stay under the requests-per-minute limit


def ask(haystack: str) -> str:
    # The question goes LAST: the card says instructions are followed best at the edges.
    prompt = f"{haystack}\n\nUsing only the text above, answer briefly. {QUESTION}"
    result = client.interactions.create(model=MODEL, input=prompt)
    # Pylance thinks create() may return a stream, because MODEL is a plain str.
    # Here it is always a normal reply, so read output_text by name; None becomes "".
    return getattr(result, "output_text", None) or ""


print(f"model: {MODEL}")
print(f"{'tokens':>7} {'needle_at':>9} {'found':>5}  reply")
for size in SIZES:
    for pos in POSITIONS:
        reply = ask(make_haystack(size, pos))
        print(f"{size:>7} {pos:>9.2f} {str(CODE in reply):>5}  {reply[:60]!r}")
        time.sleep(PAUSE)