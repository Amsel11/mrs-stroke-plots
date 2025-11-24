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
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
#from transformers import BertTokenizer

# ============================================================
# File paths
# ============================================================
CACHE_PATH = "cached_token_lengths.csv"
SAVE_PATH = "hp_token_length_histogram_mediumblue_red_darkblue.png"
DATA_PATH = "cleaned_dataset_split.csv"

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
# Style setup
# ============================================================
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.5,
    "axes.titleweight": "bold",
})

# ============================================================
# Colors
# ============================================================
hist_color     = "#9670d6"   # medium blue for bars
encoder_line   = "#6D1349"   # dark blue (encoder)
decoder_line   = "#241571"   # red (decoder)

# ============================================================
# Plot histogram
# ============================================================
plt.figure(figsize=(8, 5))
sns.histplot(token_lens, bins=60, kde=True, color=hist_color)

# Add truncation lines
plt.axvline(512, color=encoder_line, linestyle="--", linewidth=2.0, label="Encoder Limit (512)")
plt.axvline(8192, color=decoder_line, linestyle="--", linewidth=2.0, label="Generative Model Limit (8192)")

plt.xlabel("Token Count per Note")
plt.ylabel("Frequency")
plt.legend(fontsize=9, frameon=False, loc="upper right")
plt.tight_layout()

# ============================================================
# Save figure
# ============================================================
plt.savefig(SAVE_PATH, dpi=600, bbox_inches="tight")
plt.close()
print(f"✅ Token-length histogram with medium-blue bars and red/dark-blue lines saved to:\n{SAVE_PATH}")
