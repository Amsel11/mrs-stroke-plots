#!/usr/bin/env python3
"""
zero_shot_model_comparison_4panel.py
------------------------------------
Plots Raw and Binary Accuracy for zero-shot models on
discharge and 90-day mRS prediction.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.patches import Patch

# --- Save path ---
save_dir = os.path.dirname(__file__)
save_path = os.path.join(save_dir, "zero_shot_accuracy_4panel_discharge_vs_90day_original.png")

# --------------------------------------------------
# FINAL MODEL ORDER (Lang-1 removed)
# --------------------------------------------------
models = ["BERT + RF", "NYUTron + RF", "Llama", "MedGemma"]

# --------------------------------------------------
# VALUES WITH LANG-1 REMOVED (last entry removed from each array)
# --------------------------------------------------

raw_means_dis    = np.array([0.306, 0.356, 0.176, 0.256])
binary_means_dis = np.array([0.598, 0.720, 0.652, 0.664])

raw_errs_dis     = np.array([0.026, 0.028, 0.023, 0.026])
binary_errs_dis  = np.array([0.029, 0.027, 0.028, 0.029])

raw_means_90     = np.array([0.286, 0.317, 0.183, 0.241])
binary_means_90  = np.array([0.652, 0.799, 0.656, 0.670])

raw_errs_90      = np.array([0.058, 0.060, 0.051, 0.054])
binary_errs_90   = np.array([0.119, 0.051, 0.067, 0.063])

# -------------------------------------------------
# COLORS (Encoders vs Decoders)
# -------------------------------------------------
colors = ["#A689E1", "#A689E1", "#663399", "#663399"]

# -------------------------------------------------
# CLD LETTERS — trimmed to 4 models
# -------------------------------------------------
cld_dis_raw = ["a", "b", "c", "d"]
cld_dis_bin = ["a", "b", "c", "c"]

cld_90_raw  = ["ab", "a", "b", "ab"]
cld_90_bin  = ["a", "b", "a", "a"]

# --- Figure setup ---
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
plt.subplots_adjust(hspace=0.25, wspace=0.2)
x = np.arange(len(models))


def plot_panel(ax, means, errs, title, ylim, ylabel=False, cld=None):
    ax.set_axisbelow(True)
    ax.bar(x, means, yerr=errs, capsize=5, color=colors)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha='right', fontsize=11)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=13, fontweight="bold")

    if ylabel:
        ax.set_ylabel("Accuracy", fontsize=12)

    ax.grid(axis='y', linestyle='--', alpha=0.6)

    # Add numeric labels & CLD
    for i, (m, e) in enumerate(zip(means, errs)):
        num_y = m + e + 0.01
        ax.text(i, num_y, f"{m:.2f}", ha='center',
                fontsize=10, fontweight='medium')

        if cld is not None:
            ax.text(i, num_y + 0.055, cld[i],
                    ha='center', fontsize=13,
                    fontweight='bold', color='black')


# --- Top row: Discharge ---
plot_panel(axes[0, 0], raw_means_dis, raw_errs_dis,
           "Accuracy — Discharge", (0, 1), ylabel=True, cld=cld_dis_raw)
axes[0, 0].text(-0.15, 1.05, "A", transform=axes[0, 0].transAxes,
                fontsize=18, fontweight='bold')

plot_panel(axes[0, 1], binary_means_dis, binary_errs_dis,
           "Binary Accuracy — Discharge", (0, 1), cld=cld_dis_bin)
axes[0, 1].text(-0.15, 1.05, "B", transform=axes[0, 1].transAxes,
                fontsize=18, fontweight='bold')

# --- Bottom row: 90-Day ---
plot_panel(axes[1, 0], raw_means_90, raw_errs_90,
           "Accuracy — 90-Day", (0, 1), ylabel=True, cld=cld_90_raw)
axes[1, 0].text(-0.15, 1.05, "C", transform=axes[1, 0].transAxes,
                fontsize=18, fontweight='bold')

plot_panel(axes[1, 1], binary_means_90, binary_errs_90,
           "Binary Accuracy — 90-Day", (0, 1), cld=cld_90_bin)
axes[1, 1].text(-0.15, 1.05, "D", transform=axes[1, 1].transAxes,
                fontsize=18, fontweight='bold')

# -------------------------------------------------
# LEGEND (Lang-1 removed)
# -------------------------------------------------
legend_patches = [
    Patch(facecolor="#A689E1", label="Encoders (Frozen BERT, NYUTron)"),
    Patch(facecolor="#663399", label="Decoders (Frozen Llama, MedGemma)")
]

fig.legend(handles=legend_patches,
           loc="lower center",
           ncol=2,
           fontsize=12,
           frameon=False,
           bbox_to_anchor=(0.5, -.01))

fig.suptitle("Frozen Model Comparison",
             fontsize=16, fontweight="bold", y=0.97)

plt.savefig(save_path, dpi=300, bbox_inches="tight")
print(f"✅ Figure saved to: {save_path}")
