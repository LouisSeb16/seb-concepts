import tiktoken

# An "encoding" is a fixed vocabulary of pieces plus the rules for splitting text into them.
# cl100k_base is the one used by GPT-4-era OpenAI models.
enc = tiktoken.get_encoding("cl100k_base")


def show(text: str) -> None:
    ids = enc.encode(text)                      # text -> list of integer token IDs
    pieces = [enc.decode([i]) for i in ids]     # each ID back to the text it stands for
    print(f"{len(ids):>3} tokens | {text!r}")
    print("    pieces:", pieces)
    print("    ids:   ", ids)
    print()


for t in [
    "Tokenization is unbelievable!",
    "def get_price(item):",
    "strawberry",
]:
    show(t)