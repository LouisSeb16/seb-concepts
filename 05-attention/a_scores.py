import numpy as np

tokens = ["animal", "street", "it"]

# One row per token, 2 numbers per row (so every row is a point on a flat page).
# Q = what each token is looking for.  K = what each token advertises.
Q = np.array([[1, 0],
              [0, 1],
              [2, 0]], dtype=float)
K = np.array([[2, 0],
              [0, 2],
              [0, 1]], dtype=float)

d = Q.shape[1]                      # 2 numbers per token
scores = Q @ K.T / np.sqrt(d)       # every query against every key

print("rows = who is asking, columns = who is being looked at")
print("          ", tokens)
for name, row in zip(tokens, scores.round(2)):
    print(f"{name:<8}", row)