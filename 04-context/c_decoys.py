import os
import time

from dotenv import load_dotenv
from google import genai

from a_haystack import QUESTION, make_haystack

load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL = os.environ["LLM_MODEL"]
client = genai.Client(api_key=API_KEY)

CODE = "7413"  # the real answer, inside NEEDLE in a_haystack.py
DECOYS = [  # (where to insert, as a fraction of the text, line)
    (0.2, "The access code for the storage room is 5920."),
    (0.8, "The access code for the server room is 3186."),
]
DECOY_CODES = ["5920", "3186"]
SIZE = 20_000
POSITIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
PAUSE = 6


def with_decoys(text: str) -> str:
    lines = text.split("\n")
    for frac, decoy in DECOYS:
        lines.insert(int(len(lines) * frac), decoy)
    return "\n".join(lines)


# Copied from b_needle.py. We'll move it to one shared file once there are three copies.
def ask(haystack: str) -> str:
    prompt = f"{haystack}\n\nUsing only the text above, answer briefly. {QUESTION}"
    result = client.interactions.create(model=MODEL, input=prompt)
    return getattr(result, "output_text", None) or ""


print(f"model: {MODEL}, size: {SIZE} tokens, decoys: {len(DECOYS)}")
print(f"{'needle_at':>9} {'right':>5} {'fooled':>6}  reply")
for pos in POSITIONS:
    reply = ask(with_decoys(make_haystack(SIZE, pos)))
    right = CODE in reply
    fooled = any(code in reply for code in DECOY_CODES)
    print(f"{pos:>9.2f} {str(right):>5} {str(fooled):>6}  {reply[:60]!r}")
    time.sleep(PAUSE)