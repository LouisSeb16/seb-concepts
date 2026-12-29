import numpy as np

from attention import softmax

rng = np.random.default_rng(0)   # seeded, so you get the same numbers I would
N_KEYS = 8                       # one query looks at 8 tokens
TRIALS = 2000                    # repeat with fresh random vectors and average

print(f"{'d':>5} {'std raw':>8} {'std scaled':>10} {'top weight raw':>15} {'top weight scaled':>18}")
for d in (2, 16, 64, 512):
    q = rng.standard_normal((TRIALS, 1, d))
    k = rng.standard_normal((TRIALS, N_KEYS, d))
    raw = (q * k).sum(axis=-1)          # dot products: TRIALS x N_KEYS scores
    scaled = raw / np.sqrt(d)
    top_raw = softmax(raw).max(axis=-1).mean()        # avg share taken by the winning token
    top_scaled = softmax(scaled).max(axis=-1).mean()
    print(f"{d:>5} {raw.std():>8.2f} {scaled.std():>10.2f} {top_raw:>15.2f} {top_scaled:>18.2f}")