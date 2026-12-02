"""
Phase 1b: exploratory figures for the report (run after 01_prepare_data.py).

Writes to figures/:
  fig1_train_class_counts.png   training images per class (cat and bobcat highlighted)
  fig2_infrared_share.png       share of infrared (grayscale) frames per class, training split
  fig3_cat_bobcat_cameras.png   cat and bobcat training images by camera (background-shortcut risk)
  fig4_sample_grid.png          two random training images per class

Run:  python 02_eda.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

FOREST, AMBER, INK, MUTED, GRID = "#1F3B2D", "#C98A1C", "#1B1F1C", "#5F6B66", "#E3E8E0"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight",
})
os.makedirs("figures", exist_ok=True)
df = pd.read_csv("data/manifest.csv")
train = df[df.split == "train"]
SPOT = {"cat", "bobcat"}


def hbar(series, title, xlabel, fname, fmt):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(s) + 1))
    colors = [AMBER if c in SPOT else FOREST for c in s.index]
    ax.barh(s.index, s.values, color=colors, height=0.6)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for y, v in enumerate(s.values):
        ax.text(v, y, " " + fmt(v), va="center", fontsize=8, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.text(0, -0.1 - 0.02 * len(s) / 12, "Amber = spotlight pair (cat, bobcat)", transform=ax.transAxes,
            fontsize=8, color=MUTED, va="top")
    fig.savefig(os.path.join("figures", fname))
    plt.close(fig)


hbar(train.label.value_counts(), "Training images per class (CCT-20)", "Images", "fig1_train_class_counts.png",
     lambda v: f"{int(v):,}")
hbar(train.groupby("label").is_ir.mean() * 100, "Share of infrared (grayscale) frames, training split",
     "% of class images", "fig2_infrared_share.png", lambda v: f"{v:.0f}%")

# Fig 3: cat vs. bobcat by camera
cb = train[train.label.isin(SPOT)].groupby(["location", "label"]).size().unstack(fill_value=0)
cb = cb.reindex(columns=["cat", "bobcat"], fill_value=0)
cb = cb.loc[cb.sum(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(7, 3.2))
x = range(len(cb))
w = 0.38
ax.bar([i - w / 2 for i in x], cb["cat"], width=w, color=AMBER, label="Cat")
ax.bar([i + w / 2 for i in x], cb["bobcat"], width=w, color=FOREST, label="Bobcat")
ax.set_xticks(list(x))
ax.set_xticklabels([str(l) for l in cb.index], rotation=0)
ax.set_xlabel("Camera location ID")
ax.set_ylabel("Training images")
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Cat and bobcat training images by camera")
fig.savefig(os.path.join("figures", "fig3_cat_bobcat_cameras.png"))
plt.close(fig)

# Fig 4: sample grid, two random training images per class
classes = list(json.load(open("data/classes.json")))
fig, axes = plt.subplots(4, 6, figsize=(12, 7))
for k, c in enumerate(classes[:12]):
    picks = train[train.label == c].sample(n=min(2, (train.label == c).sum()), random_state=5660)
    for j in range(2):
        ax = axes.flat[k * 2 + j]
        ax.axis("off")
        if j < len(picks):
            ax.imshow(Image.open(os.path.join("data", picks.iloc[j].path_256)))
            ax.set_title(c + (" (IR)" if picks.iloc[j].is_ir else ""), fontsize=9,
                         color=AMBER if c in SPOT else INK, fontweight="bold" if c in SPOT else "normal")
for ax in axes.flat[len(classes[:12]) * 2:]:
    ax.axis("off")
fig.suptitle("Random training images per class (CCT-20)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig4_sample_grid.png"))
plt.close(fig)

print("Saved figures to figures/:", ", ".join(sorted(os.listdir("figures"))))
