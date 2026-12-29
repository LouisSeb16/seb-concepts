import numpy as np

tokens = ["animal", "street", "it"]

Q = np.array([[1, 0], [0, 1], [2, 0]], dtype=float)
K = np.array([[2, 0], [0, 2], [0, 1]], dtype=float)
V = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)  # what each token hands over when attended to


def softmax(x: np.ndarray) -> np.ndarray:
    # Subtracting the row max changes nothing mathematically, but stops exp() overflowing on big numbers.
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


scores = Q @ K.T / np.sqrt(Q.shape[1])
weights = softmax(scores)    # each row now sums to 1
output = weights @ V         # each token's new vector: a weighted mix of everyone's V

print("attention weights (as %), rows = asking, columns = looked at")
print("          ", tokens)
for name, row in zip(tokens, (weights * 100).round(0)):
    print(f"{name:<8}", row)

print("\nrow sums:", weights.sum(axis=1))
print("\noutput vectors:")
for name, row in zip(tokens, output.round(2)):
    print(f"{name:<8}", row)