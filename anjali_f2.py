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
import json
from matplotlib.patches import Patch
import seaborn as sns
# Global style for cleaner, publication-style figures
sns.set_theme(style="whitegrid")Remove-Item -Recurse -Force .git
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})


# --- Save path ---
save_dir = os.path.dirname(__file__)
save_path_zero_shot = os.path.join(save_dir, "accuracy_4panel_discharge_vs_90day_zero_shot.png")
save_path_finetuned = os.path.join(save_dir, "accuracy_4panel_discharge_vs_90day_finetuned.png")
model_names_path = os.path.join(save_dir, "model_names.json")

# --------------------------------------------------
# FINAL MODEL ORDER (Lang-1 removed)
# --------------------------------------------------
# Load model names, colors, and labels from JSON
with open(model_names_path, "r") as f:
    model_names = json.load(f)

# --- Legend patches: just 2 groups (encoders vs generative) ---
legend_patches = [
    Patch(
        facecolor=model_names[list(model_names.keys())[i]]["color"],
        label=model_names[list(model_names.keys())[i]]["label"],
    )
    for i in [0, 2]
]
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
# CLD LETTERS — trimmed to 4 models
# -------------------------------------------------
cld_dis_raw = ["a", "b", "c", "d"]
cld_dis_bin = ["a", "b", "c", "c"]

cld_90_raw  = ["ab", "a", "b", "ab"]
cld_90_bin  = ["a", "b", "a", "a"]

# --- Figure setup ---
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
plt.subplots_adjust(hspace=0.4, wspace=0.25, top=0.9, bottom=0.12)
models = list(model_names.keys())
x = np.arange(len(models))


def plot_panel(ax, means, errs, title, ylim, ylabel=False, cld=None):
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.bar(
        x,
        means,
        yerr=errs,
        capsize=4,
        color=[model_names[m]["color"] for m in models],
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha='right', fontsize=11)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=13, fontweight="bold")

    if ylabel:
        ax.set_ylabel("Accuracy", fontsize=12)

    # Light, unobtrusive horizontal grid
    ax.grid(axis='y', linestyle='--', alpha=0.25)
    ax.grid(axis='x', visible=False)  # Explicitly turn off vertical gridlines

    for i, (m, e) in enumerate(zip(means, errs)):
        y = m + e + 0.025
        ax.text(i, y, f"{m:.2f}", ha='center', va='bottom', fontsize=10, fontweight='medium', color='#444444')
        if cld is not None:
            ax.text(i, y + 0.055, cld[i],
                    ha='center', va='bottom', fontsize=12, fontweight='bold', color='#444444')




# --- Top row: Discharge ---
plot_panel(axes[0, 0], raw_means_dis, raw_errs_dis,
           "Discharge Accuracy", (0, 1), ylabel=True, cld=cld_dis_raw)
axes[0, 0].text(-0.15, 1.05, "A", transform=axes[0, 0].transAxes,
                fontsize=18, fontweight='bold')

plot_panel(axes[0, 1], binary_means_dis, binary_errs_dis,
           "Discharge Accuracy (Binary)", (0, 1), cld=cld_dis_bin)
axes[0, 1].text(-0.15, 1.05, "B", transform=axes[0, 1].transAxes,
                fontsize=18, fontweight='bold')

# --- Bottom row: 90-Day ---
plot_panel(axes[1, 0], raw_means_90, raw_errs_90,
           "90-Day Accuracy", (0, 1), ylabel=True, cld=cld_90_raw)
axes[1, 0].text(-0.15, 1.05, "C", transform=axes[1, 0].transAxes,
                fontsize=18, fontweight='bold')

plot_panel(axes[1, 1], binary_means_90, binary_errs_90,
           "90-Day Accuracy (Binary)", (0, 1), cld=cld_90_bin)
axes[1, 1].text(-0.15, 1.05, "D", transform=axes[1, 1].transAxes,
                fontsize=18, fontweight='bold')

# -------------------------------------------------
# LEGEND (Lang-1 removed)
# -------------------------------------------------

fig.legend(handles=legend_patches,
           loc="upper center",
           ncol=2,
           fontsize=12,
           frameon=False,
           bbox_to_anchor=(0.5, 0.02))

#fig.suptitle("Zero-Shot Model Comparison",
 #            fontsize=16, fontweight="bold", y=0.97)

plt.savefig(save_path_zero_shot, dpi=300, bbox_inches="tight")
print(f"✅ Figure saved to: {save_path_zero_shot}")

# -------------------------------------------------
# FINE-TUNED MODEL COMPARISON
# -------------------------------------------------
"""
finetuned_model_comparison_4panel.py
Fine-tuned models — correct ordering, encoder/decoder colors,
CLD letters, and legend (matches zero-shot style).
"""


# -------------------------------------------------
# VALUES (Lang-1 removed) FINE-TUNED
# -------------------------------------------------

raw_means_dis = np.array([0.274, 0.329, 0.420, 0.427])
raw_errs_dis  = np.array([0.026, 0.029, 0.030, 0.030])

binary_means_dis = np.array([0.704, 0.729, 0.750, 0.747])
binary_errs_dis  = np.array([0.028, 0.026, 0.026, 0.026])

raw_means_90 = np.array([0.215, 0.215, 0.339, 0.317])
raw_errs_90  = np.array([0.056, 0.058, 0.060, 0.062])

binary_means_90 = np.array([0.721, 0.753, 0.763, 0.759])
binary_errs_90  = np.array([0.060, 0.056, 0.056, 0.054])

# -------------------------------------------------
# CLD LETTERS FINE-TUNED
# -------------------------------------------------
cld_dis_raw = ["a", "b", "c", "c"]
cld_dis_bin = ["a", "b", "b", "b"]

cld_90_raw = ["a", "a", "b", "ab"]
cld_90_bin = ["a", "b", "ab", "ab"]

# -------------------------------------------------
# Figure Layout
# -------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
plt.subplots_adjust(hspace=0.4, wspace=0.25, top=0.9, bottom=0.12)
x = np.arange(len(models))



# -------------------------------------------------
# Top row (Discharge)
# -------------------------------------------------
plot_panel(axes[0, 0], raw_means_dis, raw_errs_dis,
           "Discharge Accuracy", (0, 1),
           ylabel=True, cld=cld_dis_raw)
axes[0, 0].text(-0.15, 1.05, "A", transform=axes[0, 0].transAxes,
                fontsize=18, fontweight='bold')

plot_panel(axes[0, 1], binary_means_dis, binary_errs_dis,
           "Discharge Accuracy (Binary)", (0, 1),
           cld=cld_dis_bin)
axes[0, 1].text(-0.15, 1.05, "B", transform=axes[0, 1].transAxes,
                fontsize=18, fontweight='bold')

# -------------------------------------------------
# Bottom row (90-Day)
# -------------------------------------------------
plot_panel(axes[1, 0], raw_means_90, raw_errs_90,
           "90-Day Accuracy", (0, 1),
           ylabel=True, cld=cld_90_raw)
axes[1, 0].text(-0.15, 1.05, "C", transform=axes[1, 0].transAxes,
                fontsize=18, fontweight='bold')

plot_panel(axes[1, 1], binary_means_90, binary_errs_90,
           "90-Day Accuracy (Binary)", (0, 1),
           cld=cld_90_bin)
axes[1, 1].text(-0.15, 1.05, "D", transform=axes[1, 1].transAxes,
                fontsize=18, fontweight='bold')

# -------------------------------------------------
# LEGEND
# -------------------------------------------------


fig.legend(handles=legend_patches,
           loc="upper center",
           ncol=2,
           fontsize=12,
           frameon=False,
           bbox_to_anchor=(0.5, 0.02))

#fig.suptitle("Fine-Tuned Model Comparison",
 #            fontsize=16, fontweight="bold", y=0.97)

plt.savefig(save_path_finetuned, dpi=300, bbox_inches="tight")
print(f"✅ Figure saved to: {save_path_finetuned}")

