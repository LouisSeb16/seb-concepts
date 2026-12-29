import matplotlib.pyplot as plt
import numpy as np

from attention import attention

tokens = ["animal", "street", "it"]
Q = np.array([[1, 0], [0, 1], [2, 0]], dtype=float)
K = np.array([[2, 0], [0, 2], [0, 1]], dtype=float)
V = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)

weights, _ = attention(Q, K, V)

fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)   # darker = looks harder
ax.set_xticks(range(len(tokens)), labels=tokens)
ax.set_yticks(range(len(tokens)), labels=tokens)
ax.set_xlabel("looked at (keys)")
ax.set_ylabel("asking (queries)")
for i in range(len(tokens)):
    for j in range(len(tokens)):
        ax.text(j, i, f"{weights[i, j]:.0%}", ha="center", va="center",
                color="white" if weights[i, j] > 0.5 else "black")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig("heatmap.png", dpi=150)
print("saved heatmap.png")