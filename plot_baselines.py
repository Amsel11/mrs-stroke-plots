import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# Read summary metrics that compare_baselines already wrote
summary = pd.read_csv("comparison.csv")

# (optional) keep only models you care about and sort
summary = summary.set_index("Model").loc[["Zhang", "Sung", "LLaMA8B"]].reset_index()

plt.figure(figsize=(6, 4))
sns.barplot(
    data=summary,
    x="Model",
    y="BinaryAcc",       # use binary accuracy so Sung has values
    color="#D6C1E8",
    edgecolor="white",
)
plt.ylabel("Binary accuracy (mRS ≥ 3)")
plt.tight_layout()
plt.savefig("baseline_accuracy.png", dpi=600, bbox_inches="tight")
plt.close()