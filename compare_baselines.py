#!/usr/bin/env python3
"""
Runs:
  - Zhang baseline (Age + NIHSS ordinal regression)
  - Sung baseline (ClinicalBERT + Age + NIHSS logistic) — BINARY ONLY
  - Fine-tuned LLaMA-8B (LoRA checkpoint-4938)

Outputs:
  - comparison.csv (summary table with metrics + CI)
  - bootstraps_MODEL.csv (per-bootstrap metrics)
  - predictions_MODEL.csv (per-patient predictions)
  - significance_tests.csv (pairwise model comparisons)
"""

import os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.contingency_tables import mcnemar
from scipy import stats
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset as HFDataset
from tqdm import tqdm
from peft import PeftModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Helpers ----------------
def mae_fn(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def oneoff_fn(y_true, y_pred):
    return (np.abs(y_true - y_pred) <= 1).mean()

def raw_acc_fn(y_true, y_pred):
    return (np.array(y_true) == np.array(y_pred)).mean()

def binary_acc_fn(y_true, prob):
    return ((y_true > 2) == (prob > 0.5)).mean()

def auc_fn(y_true, prob):
    return roc_auc_score(y_true > 2, prob)

def bootstrap_metrics(y_true, y_pred, prob, n_boot=1000, seed=42):
    """Full bootstrap used for Zhang and LLaMA (ordinal-capable)."""
    rng = np.random.RandomState(seed)
    metrics = { "MAE": [], "OneOffAcc": [], "BinaryAcc": [], "AUC": [], "Accuracy": [] }
    y_true, y_pred, prob = np.array(y_true), np.array(y_pred), np.array(prob)

    for _ in range(n_boot):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        yt, yp, pr = y_true[idx], y_pred[idx], prob[idx]
        try:
            metrics["MAE"].append(mae_fn(yt, yp))
            metrics["OneOffAcc"].append(oneoff_fn(yt, yp))
            metrics["BinaryAcc"].append(binary_acc_fn(yt, pr))
            metrics["AUC"].append(auc_fn(yt, pr))
            metrics["Accuracy"].append(raw_acc_fn(yt, yp))
        except ValueError:
            continue

    return pd.DataFrame(metrics)


def bootstrap_binary_only(y_true, prob, n_boot=1000, seed=42):
    """Used for Sung baseline — ONLY binary performance."""
    rng = np.random.RandomState(seed)
    metrics = { "BinaryAcc": [], "AUC": [] }
    y_true = np.array(y_true)
    prob = np.array(prob)

    for _ in range(n_boot):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        yt, pr = y_true[idx], prob[idx]
        metrics["BinaryAcc"].append(binary_acc_fn(yt, pr))
        metrics["AUC"].append(auc_fn(yt, pr))

    return pd.DataFrame(metrics)


def summarize_bootstrap(df):
    out = {}
    for col in df.columns:
        vals = df[col].dropna()
        m = vals.mean()
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[col] = m
        out[f"{col}_CI_low"] = lo
        out[f"{col}_CI_high"] = hi
    return out

# ---------------- Dataset ----------------
DATA_CSV = "/gpfs/data/oermannlab/users/akk8315/mrs_project/datasets/90day_with_NIHSS_cleaned_with_age.csv"

TEXT_COL = "h&p"
LABEL_COL = "Post Discharge 90-d mRS Score"
AGE_COL = "Age:"
NIHSS_COL = "If_performed_what is the first NIH Stroke Scale total score recorded by hospital personnel_"

df = pd.read_csv(DATA_CSV)
print(f"Raw df shape: {df.shape}")

df = df.dropna(subset=[TEXT_COL, LABEL_COL, AGE_COL, NIHSS_COL, "split"]).copy()
print(f"Filtered df shape: {df.shape}")

df = df[df[TEXT_COL].str.strip() != ""]
df[LABEL_COL] = df[LABEL_COL].astype(int)
df["mrs_binary"] = (df[LABEL_COL] >= 3).astype(int)

train_df = df[df["split"] == "train"].copy()
test_df  = df[df["split"] == "test"].copy()

results = []
all_boots = {}
pred_dfs = {}

# ============================================================
# 1. Zhang baseline (ordinal)
# ============================================================
print("=== Zhang baseline ===")

mod = OrderedModel(endog=train_df[LABEL_COL], exog=train_df[[AGE_COL, NIHSS_COL]], distr="logit")
res = mod.fit(method="bfgs", disp=False)

pred_probs = res.predict(test_df[[AGE_COL, NIHSS_COL]])
y_pred = pred_probs.values.argmax(axis=1)
prob_mRSge3 = pred_probs.iloc[:, 3:].sum(axis=1).values

zhang_df = pd.DataFrame({
    "True_mRS": test_df[LABEL_COL].values,
    "Pred_mRS": y_pred,
    "Prob_mRSge3": prob_mRSge3,
    "Model": "Zhang"
})
zhang_df.to_csv("predictions_zhang.csv", index=False)
pred_dfs["Zhang"] = zhang_df

boots = bootstrap_metrics(zhang_df["True_mRS"], zhang_df["Pred_mRS"], zhang_df["Prob_mRSge3"])
boots.to_csv("bootstraps_zhang.csv", index=False)
all_boots["Zhang"] = boots
results.append({"Model": "Zhang", **summarize_bootstrap(boots)})

# ============================================================
# 2. Sung baseline — BINARY ONLY
# ============================================================
print("=== Sung baseline (binary only) ===")

MODEL_ID = "emilyalsentzer/Bio_ClinicalBERT"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def preprocess(examples):
    return tokenizer(examples[TEXT_COL], truncation=True, padding="max_length", max_length=512)

def make_dataset(df):
    dset = HFDataset.from_pandas(df[[TEXT_COL, "mrs_binary"]])
    dset = dset.map(preprocess, batched=True)
    dset = dset.rename_column("mrs_binary", "labels")
    dset.set_format(type="torch", columns=["input_ids","attention_mask","labels"])
    return dset

subtrain_df, val_df = train_test_split(train_df, test_size=0.2,
                                       stratify=train_df["mrs_binary"], random_state=42)

train_dataset = make_dataset(subtrain_df)
val_dataset   = make_dataset(val_df)
test_dataset  = make_dataset(test_df)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2)

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="sung_tmp",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        num_train_epochs=3,
        weight_decay=0.01,
        save_strategy="no",
        report_to="none",
        seed=42,
    ),
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
)

trainer.train()

test_probs = torch.nn.Softmax(dim=1)(torch.tensor(trainer.predict(test_dataset).predictions))[:,1].numpy()
train_probs = torch.nn.Softmax(dim=1)(torch.tensor(trainer.predict(train_dataset).predictions))[:,1].numpy()

X_train_combo = subtrain_df[[AGE_COL, NIHSS_COL]].copy()
X_train_combo["hpi_prob"] = train_probs

logreg = LogisticRegression(max_iter=1000).fit(X_train_combo, subtrain_df["mrs_binary"])

X_test_combo = test_df[[AGE_COL, NIHSS_COL]].copy()
X_test_combo["hpi_prob"] = test_probs

sung_preds = logreg.predict_proba(X_test_combo)[:,1]

# ---- BINARY ONLY ----
sung_df = pd.DataFrame({
    "True_mRS": test_df[LABEL_COL].values,
    "Pred_binary": (sung_preds > 0.5).astype(int),   # binary only
    "Prob_mRSge3": sung_preds,
    "Model": "Sung"
})
sung_df.to_csv("predictions_sung.csv", index=False)
pred_dfs["Sung"] = sung_df

# Binary-only bootstrap
boots = bootstrap_binary_only(sung_df["True_mRS"], sung_df["Prob_mRSge3"])
boots.to_csv("bootstraps_sung_binary.csv", index=False)
all_boots["Sung"] = boots

# Summary: only binary metrics retained
row = {"Model": "Sung"}
for col in ["BinaryAcc", "AUC"]:
    m = boots[col].mean()
    lo, hi = np.percentile(boots[col], [2.5, 97.5])
    row[col] = m
    row[f"{col}_CI_low"] = lo
    row[f"{col}_CI_high"] = hi
results.append(row)

# ============================================================
# 3. LLaMA-8B (ordinal)
# ============================================================
print("=== LLaMA-8B Fine-Tuned baseline ===")

BASE_MODEL = "meta-llama/Llama-3.1-8B"
ADAPTER = "/gpfs/data/oermannlab/users/akk8315/mrs_project/final/done/Decoders/Llama8b/Finetuned/llama8b_90days_finetune_no_grad_ckpt/llama8b_lora_fulltrain_test_90day/final_model/checkpoint-4938"

base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True,
    num_labels=7,
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)
base_model.to(device)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER,
    adapter_name="default",
    torch_dtype=base_model.dtype,
)

model = model.merge_and_unload()
model.eval()

MAX_LLAMA_TOKENS = 8000
preds, probs, labels = [], [], []

print("Running LLaMA inference…")
for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting (LLaMA-8B)"):

    inputs = tokenizer(
        row[TEXT_COL],
        truncation=True,
        max_length=MAX_LLAMA_TOKENS,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits.float()
        p = torch.softmax(logits, dim=1).cpu().numpy().squeeze()

    preds.append(int(np.argmax(p)))
    probs.append(float(p[3:].sum()))
    labels.append(int(row[LABEL_COL]))

llama_df = pd.DataFrame({
    "True_mRS": labels,
    "Pred_mRS": preds,
    "Prob_mRSge3": probs,
    "Model": "LLaMA8B"
})
llama_df.to_csv("predictions_llama8b.csv", index=False)
pred_dfs["LLaMA8B"] = llama_df

boots = bootstrap_metrics(llama_df["True_mRS"], llama_df["Pred_mRS"], llama_df["Prob_mRSge3"])
boots.to_csv("bootstraps_llama8b.csv", index=False)

all_boots["LLaMA8B"] = boots
results.append({"Model": "LLaMA8B", **summarize_bootstrap(boots)})

# ============================================================
# 4. Save comparison + significance tests
# ============================================================
print("=== Saving comparison and significance tests ===")

summary_df = pd.DataFrame(results)
summary_df.to_csv("comparison.csv", index=False)

# SIGNIFICANCE PAIRS:
# ---------------------------------------------
# ORDINAL METRICS:
#   ✔ Zhang vs LLaMA8B only
#
# BINARY METRICS:
#   ✔ Zhang vs Sung
#   ✔ LLaMA vs Sung
#   ✔ Zhang vs LLaMA
#
# NOTE: Sung appears ONLY in binary pairs.
# ---------------------------------------------
ordinal_pairs = [
    ("Zhang", "LLaMA8B"),
]

binary_pairs = [
    ("Zhang", "Sung"),
    ("LLaMA8B", "Sung"),
    ("Zhang", "LLaMA8B"),
]

# ============================================================
# ALIGN ROWS FOR PAIRWISE TESTING
# ============================================================
for name in pred_dfs:
    df = pred_dfs[name].copy()
    df["_orig_idx"] = np.arange(len(df))
    df = df.sort_values(by=["True_mRS", "_orig_idx"]).reset_index(drop=True)
    df = df.drop(columns=["_orig_idx"])
    pred_dfs[name] = df

# ============================================================
# Paired tests & significance
# ============================================================

def paired_bootstrap_pval(y_true, p1, p2, metric_fn, n_boot=5000):
    y_true = np.array(y_true)
    p1 = np.array(p1)
    p2 = np.array(p2)
    rng = np.random.default_rng(42)
    diffs = []

    for _ in range(n_boot):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        d = metric_fn(y_true[idx], p1[idx]) - metric_fn(y_true[idx], p2[idx])
        diffs.append(d)

    diffs = np.array(diffs)
    return 2 * min((diffs > 0).mean(), (diffs < 0).mean())


def delong_auc_variance(ground_truth, predictions):
    order = np.argsort(-predictions)
    label_ordered = ground_truth[order]
    distinct = np.where(np.diff(predictions[order]))[0]
    thresholds = np.r_[distinct, label_ordered.size - 1]
    tpr = np.cumsum(label_ordered)[thresholds] / label_ordered.sum()
    fpr = (1 + thresholds - np.cumsum(label_ordered)[thresholds]) / (len(label_ordered) - label_ordered.sum())
    auc = np.trapz(tpr, fpr)
    return auc, np.var(tpr - fpr)


def delong_test(y_true_binary, pred1, pred2):
    auc1, var1 = delong_auc_variance(y_true_binary, pred1)
    auc2, var2 = delong_auc_variance(y_true_binary, pred2)
    se = np.sqrt(var1 + var2)
    z = (auc1 - auc2) / se
    return 2 * (1 - stats.norm.cdf(abs(z)))


def mcnemar_accuracy_test(y_true, p1, p2):
    correct1 = (p1 == y_true)
    correct2 = (p2 == y_true)
    b01 = np.sum((correct1 == 0) & (correct2 == 1))
    b10 = np.sum((correct1 == 1) & (correct2 == 0))
    table = [[0, b01], [b10, 0]]
    return mcnemar(table, exact=True).pvalue


def mcnemar_binary_test(y_true, prob1, prob2):
    b1 = (y_true >= 3) == (prob1 > 0.5)
    b2 = (y_true >= 3) == (prob2 > 0.5)
    b01 = np.sum((b1 == 0) & (b2 == 1))
    b10 = np.sum((b1 == 1) & (b2 == 0))
    table = [[0, b01], [b10, 0]]
    return mcnemar(table, exact=True).pvalue


# ============================================================
# Run comparisons
# ============================================================

rows = []

# ---------- ORDINAL METRICS (Zhang ↔ LLaMA only) ----------
for m1, m2 in ordinal_pairs:
    df1 = pred_dfs[m1]
    df2 = pred_dfs[m2]

    # Both models have Pred_mRS
    y     = df1["True_mRS"].values
    p1    = df1["Pred_mRS"].values
    p2    = df2["Pred_mRS"].values

    rows.append({
        "Model1": m1,
        "Model2": m2,
        "MAE_p": paired_bootstrap_pval(y, p1, p2, mae_fn),
        "OneOff_p": paired_bootstrap_pval(y, p1, p2, oneoff_fn),
        "RawAcc_p": mcnemar_accuracy_test(y, p1, p2),
    })


# ---------- BINARY METRICS (Zhang ↔ Sung, LLaMA ↔ Sung, Zhang ↔ LLaMA) ----------
for m1, m2 in binary_pairs:
    df1 = pred_dfs[m1]
    df2 = pred_dfs[m2]

    y     = df1["True_mRS"].values
    prob1 = df1["Prob_mRSge3"].values
    prob2 = df2["Prob_mRSge3"].values

    y_bin = (y >= 3).astype(int)

    rows.append({
        "Model1": m1,
        "Model2": m2,
        "BinaryAcc_p": mcnemar_binary_test(y, prob1, prob2),
        "AUC_p": delong_test(y_bin, prob1, prob2),
    })

out_df = pd.DataFrame(rows)
out_df.to_csv("significance_tests.csv", index=False)

print(" All done! Saved: comparison.csv, significance_tests.csv, bootstraps_*.csv, and predictions_*.csv")
