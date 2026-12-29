import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

# The same sentence ("Good morning, how are you today?") in four languages.
# The Yoruba is my attempt; swap in a sentence from any language you know.
SAMPLES = {
    "English":  "Good morning, how are you today?",
    "Spanish":  "Buenos días, ¿cómo estás hoy?",
    "Yoruba":   "Ẹ kú àárọ̀, báwo ni o ṣe wà lónìí?",
    "Japanese": "おはようございます、今日はお元気ですか？",
}

print(f"{'language':<10} {'chars':>5} {'bytes':>5} {'tokens':>6} {'chars/token':>12}")
for name, text in SAMPLES.items():
    n_tokens = len(enc.encode(text))
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))
    print(f"{name:<10} {n_chars:>5} {n_bytes:>5} {n_tokens:>6} {n_chars / n_tokens:>12.2f}")