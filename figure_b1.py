# Source: Claude (Anthropic), AI-assisted code
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import t

csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/seed_comparison.csv"
out_path = sys.argv[2] if len(sys.argv) > 2 else "figure_b1.png"

df = pd.read_csv(csv_path).set_index("Model")
seed_cols = [c for c in df.columns if c.startswith("Seed")]

rows = [
    ("Baseline", "Baseline (unregularized)", "base"),
    ("Dropout", "Dropout (0.3)", "req"),
    ("Early Stopping", "Early stopping (patience 8)", "req"),
    ("L2 Regularization", "L2 (0.001)", "req"),
    ("Data Augmentation", "Data augmentation", "req"),
    ("Batch Normalization", "Batch normalization (extra)", "extra"),
    ("Published Baseline (PSO-CNN-I)", "PSO-CNN-I, adapted (published)", "extra"),
]
colour = {"base": "#4a4a4a", "req": "#257de0", "extra": "#f47230"}

def ci95(values):
    values = np.asarray(values, dtype=float)
    half = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return values.mean(), half

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.0, 3.3), dpi=300)
n = len(rows)

base_mean, base_half = ci95(df.loc["Baseline", seed_cols])
ax.axvspan(base_mean - base_half, base_mean + base_half, color="#e9e9e9", zorder=0, lw=0)
ax.axvline(base_mean, color="#9a9a9a", lw=1, ls="--", zorder=1)

for i, (key, label, group) in enumerate(rows):
    y = n - 1 - i
    values = df.loc[key, seed_cols].astype(float).values
    mean, half = ci95(values)
    ax.scatter(values, y + np.linspace(-0.16, 0.16, len(values)), s=14,
               color=colour[group], alpha=0.45, lw=0, zorder=2)
    ax.errorbar(mean, y, xerr=half, fmt="o", ms=6, color=colour[group], ecolor=colour[group],
                elinewidth=2, capsize=3, zorder=3, mec="white", mew=1)
    ax.text(mean + half + 0.35, y, f"{mean:.2f}", va="center", ha="left", fontsize=8,
            color="#191919", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

ax.set_yticks(range(n))
ax.set_yticklabels([r[1] for r in rows][::-1])
ax.set_xlabel("Validation accuracy (%), 5,491 validation images")
ax.set_xlim(71, 98.5)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#9a9a9a")
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#eeeeee", lw=0.8, zorder=0)
ax.set_axisbelow(True)
handles = [
    Line2D([], [], marker="o", color=colour["base"], ls="", ms=6, label="Baseline"),
    Line2D([], [], marker="o", color=colour["req"], ls="", ms=6, label="Required regularizer"),
    Line2D([], [], marker="o", color=colour["extra"], ls="", ms=6, label="Additional experiment"),
    Patch(color="#e9e9e9", label="Baseline 95% CI"),
]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=4,
          frameon=False, fontsize=8, handletextpad=0.3, columnspacing=1.2)
plt.tight_layout()
plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", out_path)
