import numpy as np
import matplotlib.pyplot as plt


def bm25_tf(freq, k1, b=0.75, dl=100, avgdl=100):
    norm = 1 - b + b * (dl / avgdl)
    return (freq * (k1 + 1)) / (freq + k1 * norm)


freq = np.linspace(0, 30, 300)
k1_values = [0.0, 0.5, 1.2, 2.5, 5.0]
colors = ["#64748b", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444"]

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=130)

for k1, color in zip(k1_values, colors):
    y = np.where(freq == 0, 0.0, 1.0) if k1 == 0 else bm25_tf(freq, k1)
    label = f"k1 = {k1:.1f}  (max = {k1 + 1:.1f})" + ("  [default]" if k1 == 1.2 else "")
    ax.plot(freq, y, label=label, color=color, linewidth=2.4)

    if k1 > 0:
        ax.axhline(k1 + 1, color=color, linestyle="--", linewidth=1, alpha=0.55)
        ax.text(30.3, k1 + 1, f"{k1 + 1:.1f}", color=color, va="center", fontsize=9, fontweight="bold")

ax.plot(freq[:40], freq[:40], color="#94a3b8", linestyle=":", linewidth=1.5, label="Linear TF (no saturation)")
ax.set_title("Effect of $k_1$ on BM25 Term Frequency Saturation:  $\\frac{f \\cdot (k_1 + 1)}{f + k_1}$", fontsize=13, pad=12)
ax.set_xlabel("Term Frequency ($f$)", fontsize=11)
ax.set_ylabel("BM25 TF Score", fontsize=11)
ax.set_xlim(0, 32)
ax.set_ylim(0, 6.5)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="upper left", frameon=True, framealpha=0.95)

plt.tight_layout()
plt.show()