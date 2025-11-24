#!/usr/bin/env python3
"""
LLaMA-8B Fine-Tuned — Discharge & 90-Day Confusion Matrices
Font styling matched to: zero_shot_model_comparison_4panel.py
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
import seaborn as sns

# =========================
# Config
# =========================
# Use the folder where this script lives as the base, so it works on the local machine.
BASE_DIR = os.path.dirname(__file__)
DISCH_BASE = BASE_DIR
DAY90_BASE = BASE_DIR

OUT_PATH = os.path.join(BASE_DIR, "llama8b_discharge_90day_confusions.png")
MODEL_NAMES_PATH = os.path.join(BASE_DIR, "model_names.json")

# Load shared model color config so colors match other figures
with open(MODEL_NAMES_PATH, "r") as f:
    MODEL_CONFIG = json.load(f)

# Create sequential colormaps based on encoder (blue) and Llama (violet) colors
encoder_base = "#155289"
llama_base = "#523675"

cmap_discharge = LinearSegmentedColormap.from_list(
    "discharge_cmap", ["#ffffff", encoder_base]
)
cmap_90day = LinearSegmentedColormap.from_list(
    "day90_cmap", ["#ffffff", llama_base]
)

# =========================
# Helper function
# =========================
def load_confusion(base_dir, phase):
    if phase == "discharge":
        pred_csv = os.path.join(base_dir, "test_predictions_discharge.csv")
        y_true_col = "Modified Rankin Scale at Discharge Total"
    else:
        pred_csv = os.path.join(base_dir, "test_predictions.csv")
        y_true_col = "Post Discharge 90-d mRS Score"

    df_preds = pd.read_csv(pred_csv)
    y_true = df_preds[y_true_col].astype(int)
    y_pred = df_preds["pred_mrs"].astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=range(7))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    return cm_norm

# Load matrices
cm_d  = load_confusion(DISCH_BASE, "discharge")
cm_90 = load_confusion(DAY90_BASE, "90day")

# =========================
# FONT / STYLE — MATCH OTHER FIGURES
# =========================
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,          # base font
    "axes.titlesize": 13,     # panel titles
    "axes.titleweight": "bold",
    "axes.labelsize": 12,     # axis labels
    "xtick.labelsize": 11,    # tick labels
    "ytick.labelsize": 11,
})

# =========================
# Layout (unchanged)
# =========================
fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
plt.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.82,
    bottom=0.10,
    wspace=0.15
)

# Turn off seaborn's grid for these image axes (we just want the heatmap cells)
for ax in axes:
    ax.grid(False)

# =========================
# Panel Lettering — MATCH ZERO-SHOT (BIGGER)
# =========================
axes[0].text(
    -0.10, 1.05, "A",
    transform=axes[0].transAxes,
    fontsize=18, fontweight="bold",
    ha="left", va="bottom"
)

axes[1].text(
    -0.10, 1.05, "B",
    transform=axes[1].transAxes,
    fontsize=18, fontweight="bold",
    ha="left", va="bottom"
)

# =========================
# Plot: Discharge
# =========================
im0 = axes[0].imshow(cm_d, cmap=cmap_discharge, vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        axes[0].text(
            j, i, f"{cm_d[i,j]:.2f}",
            ha="center", va="center",
            fontsize=9,  # numbers inside cells
        )

axes[0].set_title("Discharge", fontsize=11)
axes[0].set_xlabel("Predicted mRS")
axes[0].set_ylabel("True mRS")
axes[0].set_xticks(range(7))
axes[0].set_yticks(range(7))

for spine in axes[0].spines.values():
    spine.set_visible(False)

# =========================
# Plot: 90-Day
# =========================
im1 = axes[1].imshow(cm_90, cmap=cmap_90day, vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        axes[1].text(
            j, i, f"{cm_90[i,j]:.2f}",
            ha="center", va="center",
            fontsize=9,
        )

axes[1].set_title("90-Day", fontsize=11)
axes[1].set_xlabel("Predicted mRS")
axes[1].set_ylabel("True mRS")
axes[1].set_xticks(range(7))
axes[1].set_yticks(range(7))

for spine in axes[1].spines.values():
    spine.set_visible(False)

# =========================
# Save
# =========================
plt.tight_layout(pad=0)
plt.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.02)
plt.close()

print(f"✅ Styled confusion matrix figure saved to: {OUT_PATH}")
