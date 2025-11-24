#!/usr/bin/env python3

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import os
import json
warnings.simplefilter("ignore")

# ============================================================
# Load main discharge dataset
# ============================================================
df = pd.read_csv("cleaned_dataset_split.csv")

df.dropna(subset=["h&p", "Modified Rankin Scale at Discharge Total"], inplace=True)
df = df[df["h&p"].str.strip() != ""]

df["Discharge Date:"] = pd.to_datetime(df["Discharge Date:"], errors="coerce")
df["Discharge Year"] = df["Discharge Date:"].dt.year

df["Age"] = (
    df["Age:"] if "Age:" in df.columns 
    else (pd.Timestamp("today") - pd.to_datetime(df["Date of Birth"], errors="coerce")).dt.days // 365
)

# ============================================================
# NEW DEDUPLICATION LOGIC (PID + Admission Date pairs)
# ============================================================
admission_col = "Admission Date"  # correct column name
df[admission_col] = pd.to_datetime(df[admission_col], errors="coerce")

deduped_rows = []

for pid, group in df.groupby("PATIENT_DISPLAY_ID"):
    real_dates = group[admission_col].dropna().unique()

    if len(real_dates) > 0:
        # Each unique real date = one encounter
        for d in sorted(real_dates):
            row = (
                group[group[admission_col] == d]
                .sort_values(admission_col)
                .iloc[0]
            )
            deduped_rows.append(row)
    else:
        # No real dates → count PID once
        deduped_rows.append(group.iloc[0])

df = pd.DataFrame(deduped_rows)

print(f"Discharge dataset encounters counted: {len(df)}")

# ============================================================
# FILTER YEARS (same as before)
# ============================================================
df = df[(df["Discharge Year"] >= 2000) &
        (df["Discharge Year"] <= pd.Timestamp.today().year)]
df = df[df["Discharge Year"] != 2015]

# ============================================================
# Load 90-day dataset
# ============================================================
df_90 = pd.read_csv("cleaned_dataset_split_90day.csv")
df_90.dropna(subset=["Post Discharge 90-d mRS Score"], inplace=True)

# ============================================================
# NEW DEDUPLICATION LOGIC FOR 90-DAY DATASET
# ============================================================
admission_col_90 = "Admission Date"
df_90[admission_col_90] = pd.to_datetime(df_90[admission_col_90], errors="coerce")

deduped_rows_90 = []

for pid, group in df_90.groupby("PATIENT_DISPLAY_ID"):
    real_dates = group[admission_col_90].dropna().unique()

    if len(real_dates) > 0:
        for d in sorted(real_dates):
            row = (
                group[group[admission_col_90] == d]
                .sort_values(admission_col_90)
                .iloc[0]
            )
            deduped_rows_90.append(row)
    else:
        deduped_rows_90.append(group.iloc[0])

df_90 = pd.DataFrame(deduped_rows_90)

print(f"90-day dataset encounters counted: {len(df_90)}")

# ============================================================
# Style
# ============================================================
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.edgecolor": "#C1C0E4",  # purplestrokeouterbox
    "axes.labelcolor": "#584482",  # purpletext
    "axes.titlecolor": "#584482",
    "xtick.color": "#584482",
    "ytick.color": "#584482",
})

model_names_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "model_names.json")
with open(model_names_path, "r") as f:
    model_names = json.load(f)

# Unified purple palette
PURPLE_FILL = "#F7F2FE"
PURPLE_STROKE = "#D6C1E8"
PURPLE_TEXT = "#584482"
PURPLE_OUTER = "#C1C0E4"
PURPLE_BG = "#F8F5FE1A"
PURPLE_MSG = "#523675"

year_color = PURPLE_STROKE
mrs_palette = [
    PURPLE_FILL,
    PURPLE_STROKE,
    PURPLE_OUTER,
    PURPLE_TEXT,
    PURPLE_MSG,
    PURPLE_STROKE,
    PURPLE_TEXT,
]
sex_palette = {"Male": PURPLE_STROKE, "Female": PURPLE_MSG}

# ============================================================
# FIGURE LAYOUT (unchanged)
# ============================================================
fig = plt.figure(figsize=(14, 9), facecolor=PURPLE_BG)
grid = fig.add_gridspec(
    2, 3,
    height_ratios=[1, 1],
    width_ratios=[1, 1, 1],
    wspace=0.22,
    hspace=0.55
)

# ============================================================
# PANEL A — Year
# ============================================================
axA = fig.add_subplot(grid[0, 0])
yearc = df["Discharge Year"].value_counts().sort_index()

sns.barplot(
    x=yearc.index.astype(int),
    y=yearc.values,
    color=year_color,
    edgecolor=None, linewidth=0,
    ax=axA
)

axA.set_title("A", loc="left", fontweight="bold", pad=12)
axA.set_xlabel("Year")
axA.set_ylabel("Patients")
plt.setp(axA.get_xticklabels(), rotation=45, ha="right")

# ============================================================
# PANEL B — Age
# ============================================================
axB = fig.add_subplot(grid[0, 1])

bins = list(range(0, 101, 10))
labels = [f"{b}-{b+9}" for b in bins[:-1]]
df["Age Bin"] = pd.cut(df["Age"], bins=bins, labels=labels, right=False)

age_counts = df["Age Bin"].value_counts().reindex(labels)

sns.barplot(
    x=age_counts.index,
    y=age_counts.values,
    color=year_color,
    edgecolor=None, linewidth=0,
    ax=axB
)

axB.set_title("B", loc="left", fontweight="bold", pad=12)
axB.set_xlabel("Age (years)")
axB.set_ylabel("Patients")
plt.setp(axB.get_xticklabels(), rotation=45, ha="right")

# ============================================================
# PANEL C — Donut (Sex)
# ============================================================
axC = fig.add_subplot(grid[:, 2])   # span BOTH rows

sexc = df[df["Sex"].isin(["Male", "Female"])]["Sex"].value_counts()

wedges, texts, autotexts = axC.pie(
    sexc,
    autopct=lambda p: f"{p:.0f}%",
    startangle=90,
    colors=[sex_palette[g] for g in sexc.index],
    pctdistance=0.75,
    textprops={"fontsize": 13, "color": "white", "fontweight": "bold"}
)

for t in autotexts:
    t.set_fontsize(14)

axC.add_artist(plt.Circle((0, 0), 0.50, color="white"))
axC.set_title("C", loc="left", fontweight="bold", pad=-15)

# Slight nudge to fix alignment
pos = axC.get_position()
axC.set_position([pos.x0 - .02, pos.y0 + 0.02, pos.width, pos.height])

axC.legend(
    sex_palette.keys(),
    loc="lower center",
    bbox_to_anchor=(0.5, -0.10),
    frameon=False,
    ncol=2
)

# ============================================================
# PANEL D — Discharge mRS
# ============================================================
axD = fig.add_subplot(grid[1, 0])

mrs = df["Modified Rankin Scale at Discharge Total"].value_counts().sort_index()

sns.barplot(
    x=mrs.index,
    y=mrs.values,
    palette=mrs_palette,
    edgecolor=None, linewidth=0,
    ax=axD
)

axD.set_title("D", loc="left", fontweight="bold", pad=12)
axD.set_xlabel("mRS score at discharge")
axD.set_ylabel("Patients")

# ============================================================
# PANEL E — 90-Day mRS
# ============================================================
axE = fig.add_subplot(grid[1, 1])

mrs90 = df_90["Post Discharge 90-d mRS Score"].value_counts().sort_index()

sns.barplot(
    x=mrs90.index,
    y=mrs90.values,
    palette=mrs_palette,
    edgecolor=None, linewidth=0,
    ax=axE
)

axE.set_title("E", loc="left", fontweight="bold", pad=12)
axE.set_xlabel("mRS score at 90-day follow-up")
axE.set_ylabel("Patients")

# ============================================================
# FIGURE TITLE
# ============================================================
fig.suptitle("Overview of the Stroke Cohort", fontsize=20, fontweight="bold", y=0.98)

plt.savefig("cohort_overview_final.png", dpi=300, bbox_inches="tight")
print("Saved figure: cohort_overview_final.png")

#plt.show()
