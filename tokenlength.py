#!/usr/bin/env python3
"""
plot_token_histogram_mediumblue_red_darkblue.py
-----------------------------------------------
Generates an H&P token length histogram with:
  - Medium blue histogram bars (darker than pastel, lighter than dark navy)
  - Encoder Limit (512) → dark blue dotted line
  - Decoder Limit (8000) → red dotted line

Output:
  /gpfs/data/oermannlab/users/akk8315/mrs_project/plots/hp_token_length_histogram_mediumblue_red_darkblue.png
"""

import os
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# from transformers import BertTokenizer

# Ensure we use a non-interactive backend (no Tk / toolbar icons needed)
plt.switch_backend("Agg")

# ============================================================
# File paths (aligned with anjali_f2.py style)
# ============================================================
BASE_DIR = os.path.dirname(__file__)
CACHE_PATH = os.path.join(BASE_DIR, "cached_token_lengths.csv")
DATA_PATH = os.path.join(BASE_DIR, "cleaned_dataset_split.csv")
SAVE_PATH = os.path.join(BASE_DIR, "hp_token_length_histogram_mediumblue_red_darkblue_original.png")
MODEL_NAMES_PATH = os.path.join(BASE_DIR, "model_names.json")

with open(MODEL_NAMES_PATH, "r") as f:
    MODEL_CONFIG = json.load(f)

print(CACHE_PATH, SAVE_PATH, DATA_PATH)

# ============================================================
# Load or compute token lengths
# ============================================================
if os.path.exists(CACHE_PATH):
    token_lens = pd.read_csv(CACHE_PATH)["token_len"].tolist()
else:
    print("🔄 Token cache not found — computing token lengths...")
    df = pd.read_csv(DATA_PATH)
    df.dropna(subset=["h&p"], inplace=True)
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", truncation_side="right")
    token_lens = [len(tokenizer.tokenize(t)) for t in df["h&p"]]
    pd.DataFrame({"token_len": token_lens}).to_csv(CACHE_PATH, index=False)
    print(f"✅ Token lengths cached to: {CACHE_PATH}")

# ============================================================
# Style setup (match anjali_f2.py)
# ============================================================
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# ============================================================
# Colors (pulled from shared model_names.json for consistency)
# ============================================================
hist_color   = MODEL_CONFIG["Llama"]["color"]       # generative models color
encoder_line = MODEL_CONFIG["BERT + RF"]["color"]   # encoder models color
decoder_line = "#584482"    # second generative color (same palette)

# ============================================================
# Plot histogram (paper-style, no KDE / stubs)
# ============================================================
plt.figure(figsize=(8, 5))
ax = sns.histplot(
    token_lens,
    bins=60,
    kde=False,  # emphasize empirical distribution
    color=hist_color,
    edgecolor="white",
    linewidth=0.8,
    alpha=0.9,
)

ax = plt.gca()
ax.set_axisbelow(True)
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.grid(axis="x", linestyle="--", alpha=0.15)

# Optional: smooth KDE curve overlay (commented out for paper default)
# If you prefer a smoothed density estimate on top of the histogram,
# uncomment the block below.
# sns.kdeplot(
#     token_lens,
#     ax=ax,
#     color=decoder_line,
#     linewidth=2,
# )

# Add truncation lines
plt.axvline(512, color=encoder_line, linestyle="--", linewidth=2.0, label="Encoder  Limit (512)")
plt.axvline(8192, color=decoder_line, linestyle="--", linewidth=2.0, label="Generative Model Limit (8192)")

plt.xlabel("Token count per note")
plt.ylabel("Frequency")
#plt.title("Token Length Distribution for H&P Notes")
plt.legend(fontsize=9, frameon=False, loc="upper right")
plt.tight_layout()

# ============================================================
# Save figure
# ============================================================
plt.savefig(SAVE_PATH, dpi=600, bbox_inches="tight")
plt.close()
print(f"✅ Token-length histogram with medium-blue bars and red/dark-blue lines saved to:\n{SAVE_PATH}")
