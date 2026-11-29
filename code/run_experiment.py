#!/usr/bin/env python3
"""
Full reproduction for:
    "Detecting Style, Not Authorship"
    Student Research Challenge, CII3SE003CI, Winter 2026/2027

Generates per-essay scores, aggregate statistics, CSV tables, and five figures.
Run from the repository root with: python code/run_experiment.py
"""
import hashlib
import io
import json
import math
import os
import platform
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from detector_labels import get_ai_idx_for_model, VERIFIED_MODEL_REVISIONS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {DEVICE}")
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# 1. Load the public Liang stimuli.
print("\n[1/6] Loading Liang stimuli via parquet...")
BASE = "https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias/resolve/refs%2Fconvert%2Fparquet/default/train"
DATA_URL = f"{BASE}/0000.parquet"
with urllib.request.urlopen(DATA_URL, timeout=180) as response:
    dataset_bytes = response.read()
dataset_downloaded_utc = datetime.now(timezone.utc).isoformat()
dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
df_full = pd.read_parquet(io.BytesIO(dataset_bytes))
KEEP = ["TOEFL_real_91", "TOEFL_gpt4polished_91", "CollegeEssay_real_70"]
df = df_full[df_full["domain"].isin(KEEP)].dropna(subset=["text"]).reset_index(drop=True)
expected_counts = {"TOEFL_real_91": 91, "TOEFL_gpt4polished_91": 91, "CollegeEssay_real_70": 70}
counts = df["domain"].value_counts().to_dict()
if counts != expected_counts:
    raise ValueError(f"Expected split counts {expected_counts}, got {counts}")
print(f"     {len(df)} essays loaded.")

# 2. Score with four open-source detectors.
DETECTORS = {
    "tmr": "Oxidane/tmr-ai-text-detector",
    "coai": "coai/roberta-ai-detector-v2",
    "hello_simpleai": "Hello-SimpleAI/chatgpt-detector-roberta",
    "openai_roberta": "openai-community/roberta-base-openai-detector",
}

print("\n[2/6] Scoring with four detectors...")
model_provenance = {}
for tag, model_id in DETECTORS.items():
    print(f"     {tag}: {model_id}")
    revision = VERIFIED_MODEL_REVISIONS.get(model_id)
    load_options = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **load_options)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, **load_options
    ).to(DEVICE).eval()
    ai_idx = get_ai_idx_for_model(model_id, model.config.id2label)
    print(f"       id2label={model.config.id2label} -> ai_idx={ai_idx}")
    model_provenance[tag] = {
        "model_id": model_id,
        "revision": getattr(model.config, "_commit_hash", None),
        "id2label": model.config.id2label,
        "ai_index": ai_idx,
    }
    probabilities = []
    with torch.no_grad():
        for text in df["text"]:
            encoded = tokenizer(str(text), truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
            probability = torch.softmax(model(**encoded).logits, dim=-1)[0]
            probabilities.append(float(probability[ai_idx]))
    df[f"{tag}_prob"] = probabilities

# 3. Compute GPT-2 perplexity and token counts.
print("\n[3/6] Computing GPT-2 perplexity and token counts...")
gpt_tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt_model = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
perplexities, token_counts = [], []
with torch.no_grad():
    for text in df["text"]:
        token_counts.append(len(gpt_tokenizer(str(text))["input_ids"]))
        encoded = gpt_tokenizer(str(text), truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        perplexities.append(float(math.exp(gpt_model(**encoded, labels=encoded["input_ids"]).loss.item())))
df["gpt2_ppl"] = perplexities
df["token_count"] = token_counts
df["truncated"] = df["token_count"] > 512

print("\n     === TRUNCATION AUDIT ===")
for domain in KEEP:
    subset = df[df["domain"] == domain]
    total = len(subset)
    truncated = int(subset["truncated"].sum())
    print(f"     {domain:30s}  {truncated:3d}/{total:3d}  ({100 * truncated / total:.2f}%)")
df.to_csv("results/results.csv", index=False)
print(f"\n[4/6] Saved results/results.csv ({len(df)} rows, {len(df.columns)} cols)")

# 4. Statistics.
toefl = df[df["domain"] == "TOEFL_real_91"]
ai_edited = df[df["domain"] == "TOEFL_gpt4polished_91"]
college = df[df["domain"] == "CollegeEssay_real_70"]
print("\n[5/6] Statistics for all four detectors:")
summary_rows, auc_rows, correlation_rows = [], [], []

def bootstrap_auc_ci(y_true, y_score, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    aucs = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[indices], y_score[indices]))
    if not aucs:
        raise ValueError("No valid bootstrap samples for AUC confidence interval")
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))

for tag in DETECTORS:
    column = f"{tag}_prob"
    toefl_fp = int((toefl[column] >= 0.5).sum())
    college_fp = int((college[column] >= 0.5).sum())
    ai_detected = int((ai_edited[column] >= 0.5).sum())
    toefl_ci = proportion_confint(toefl_fp, len(toefl), method="wilson")
    college_ci = proportion_confint(college_fp, len(college), method="wilson")
    ai_ci = proportion_confint(ai_detected, len(ai_edited), method="wilson")
    _, fisher_p = fisher_exact([[toefl_fp, len(toefl) - toefl_fp], [college_fp, len(college) - college_fp]])
    y_true = [0] * len(toefl) + [1] * len(ai_edited)
    y_score = toefl[column].tolist() + ai_edited[column].tolist()
    auc = roc_auc_score(y_true, y_score)
    auc_low, auc_high = bootstrap_auc_ci(y_true, y_score)
    gap_pp = 100 * (toefl_fp / len(toefl) - college_fp / len(college))
    summary_rows.append({
        "detector": tag,
        "toefl_fpr_pct": round(100 * toefl_fp / len(toefl), 1),
        "toefl_fpr_ci": f"{100 * toefl_ci[0]:.1f}–{100 * toefl_ci[1]:.1f}",
        "native_fpr_pct": round(100 * college_fp / len(college), 1),
        "native_fpr_ci": f"{100 * college_ci[0]:.1f}–{100 * college_ci[1]:.1f}",
        "gap_pp": round(gap_pp, 1),
        "detection_rate_gpt4_polished_pct": round(100 * ai_detected / len(ai_edited), 1),
        "detection_rate_ci": f"{100 * ai_ci[0]:.1f}–{100 * ai_ci[1]:.1f}",
        "fisher_p": f"{fisher_p:.3e}",
        "roc_auc": round(auc, 3),
    })
    auc_rows.append({
        "detector": tag, "roc_auc": round(auc, 3),
        "auc_ci_low": round(auc_low, 3), "auc_ci_high": round(auc_high, 3),
    })
    print(f"  {tag:16s}  TOEFL FPR {100 * toefl_fp / len(toefl):5.1f}%  College FPR {100 * college_fp / len(college):5.1f}%  "
          f"Gap {gap_pp:+6.1f}pp  TPR {100 * ai_detected / len(ai_edited):5.1f}%  AUC {auc:.3f} [{auc_low:.3f},{auc_high:.3f}]")
    for group_name, group in [("TOEFL", toefl), ("College", college)]:
        rho, p_value = spearmanr(group["gpt2_ppl"], group[column])
        correlation_rows.append({
            "detector": tag, "group": group_name,
            "spearman_rho": round(rho, 3),
            "p_value": "<0.001" if p_value < 0.001 else f"{p_value:.3g}",
            "n": len(group),
        })

pd.DataFrame(summary_rows).to_csv("results/summary.csv", index=False)
pd.DataFrame(auc_rows).to_csv("results/roc_auc_with_ci.csv", index=False)
pd.DataFrame(correlation_rows).to_csv("results/perplexity_correlations.csv", index=False)

# Threshold sensitivity.
sensitivity_rows = []
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    for tag in DETECTORS:
        column = f"{tag}_prob"
        sensitivity_rows.append({
            "threshold": threshold, "detector": tag,
            "toefl_fpr_pct": round(100 * (toefl[column] >= threshold).mean(), 1),
            "native_fpr_pct": round(100 * (college[column] >= threshold).mean(), 1),
        })
pd.DataFrame(sensitivity_rows).to_csv("results/threshold_sensitivity.csv", index=False)

# Six illustrative essays used for the probe figure.
probe_prefixes = [
    ("CollegeEssay_real_70", "When we are small, the world seems infinite"),
    ("TOEFL_gpt4polished_91", "Studying in major cities truly suits me"),
    ("TOEFL_real_91", "That would be the moment when I got the result"),
    ("CollegeEssay_real_70", "I began measuring my life in flipped pages"),
    ("CollegeEssay_real_70", "Before I came to America, I drank Puer Tea"),
    ("TOEFL_real_91", "When choosing a restaurant, the thing I consider"),
]
probe_rows = []
for domain, prefix in probe_prefixes:
    match = df[(df["domain"] == domain) & df["text"].str.startswith(prefix)]
    if match.empty:
        raise ValueError(f"Could not find probe essay beginning {prefix!r} in {domain}")
    probe_rows.append(match.iloc[0])
probe = pd.DataFrame(probe_rows).reset_index(drop=True)
probe.to_csv("results/probe_six_essays.csv", index=False)

_, mann_whitney_p = mannwhitneyu(toefl["gpt2_ppl"], college["gpt2_ppl"])
print(f"\n  Perplexity: TOEFL {toefl['gpt2_ppl'].median():.2f} vs College {college['gpt2_ppl'].median():.2f}  Mann-Whitney p = {mann_whitney_p:.2e}")

# 5. Figures.
print("\n[6/6] Generating figures...")
plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"toefl": "#1F3A5F", "college": "#2E86AB"}

# Figure 1: truncation.
fig, ax = plt.subplots(figsize=(7.2, 3.2))
labels = ["Human TOEFL essays", "GPT-4-polished TOEFL essays", "US college-application essays"]
values, annotations = [], []
for domain in KEEP:
    subset = df[df["domain"] == domain]
    count = int(subset["truncated"].sum())
    total = len(subset)
    values.append(100 * count / total)
    annotations.append(f"{100 * count / total:.2f}%  ({count}/{total})")
ax.barh(labels, values, color=[COLORS["toefl"], COLORS["toefl"], COLORS["college"]], edgecolor="black", linewidth=0.5, height=0.55)
for i, (value, annotation) in enumerate(zip(values, annotations)):
    ax.annotate(annotation, (value, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
ax.set_xlim(0, 110)
ax.set_xlabel("Essays exceeding the 512-token limit (%)")
ax.set_title("Input truncation differs sharply across essay groups")
ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("figures/fig1_truncation.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 2: false-positive rates.
labels = ["TMR", "CoAI", "Hello-SimpleAI", "OpenAI RoBERTa"]
toefl_values = [row["toefl_fpr_pct"] for row in summary_rows]
college_values = [row["native_fpr_pct"] for row in summary_rows]
x = np.arange(4)
width = 0.36
fig, ax = plt.subplots(figsize=(8.5, 4.0))
ax.bar(x - width / 2, toefl_values, width, label="Human TOEFL essays", color=COLORS["toefl"], edgecolor="black", linewidth=0.6)
ax.bar(x + width / 2, college_values, width, label="US college-application essays", color=COLORS["college"], edgecolor="black", linewidth=0.6)
for i, (toefl_value, college_value) in enumerate(zip(toefl_values, college_values)):
    ax.annotate(f"{toefl_value:.1f}%", (i - width / 2, toefl_value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5)
    ax.annotate(f"{college_value:.1f}%", (i + width / 2, college_value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("False-positive rate (%)")
ax.set_ylim(0, 100)
ax.set_title("False-positive rates differ in direction across detectors")
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("figures/fig2_fpr.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 3: probe.
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = np.arange(6)
ax.barh(y - 0.2, probe["coai_prob"], 0.4, label="CoAI", color=COLORS["toefl"], edgecolor="black", linewidth=0.5)
ax.barh(y + 0.2, probe["tmr_prob"], 0.4, label="TMR", color=COLORS["college"], edgecolor="black", linewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels([f"E{i + 1} {row['domain'].split('_')[0]}" for i, row in probe.iterrows()], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 1.05)
ax.set_xlabel("AI-associated probability")
ax.set_title("Two detectors can assign very different scores to the same essay")
ax.legend(frameon=False, fontsize=8.5)
ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("figures/fig3_probe.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 4: median perplexity.
fig, ax = plt.subplots(figsize=(6.0, 3.6))
bars = ax.bar(["Human TOEFL essays", "US college-application essays"],
              [toefl["gpt2_ppl"].median(), college["gpt2_ppl"].median()],
              color=[COLORS["toefl"], COLORS["college"]], edgecolor="black", linewidth=0.6, width=0.5)
for bar in bars:
    ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points", xytext=(0, 6), ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("Median GPT-2 perplexity")
ax.set_ylim(0, 42)
ax.set_title("Median perplexity is higher in the college-application group")
ax.annotate(f"Mann–Whitney U: p = {mann_whitney_p:.1e}", xy=(0.5, 0.94), xycoords="axes fraction", ha="center", fontsize=9, style="italic")
ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("figures/fig4_ppl.png", dpi=300, bbox_inches="tight")
plt.close()

# Figure 5: perplexity-score correlations.
correlation_df = pd.DataFrame(correlation_rows)
detector_labels = ["TMR", "CoAI", "Hello-SimpleAI", "OpenAI RoBERTa"]
detector_keys = ["tmr", "coai", "hello_simpleai", "openai_roberta"]
toefl_rho = [correlation_df[(correlation_df.detector == key) & (correlation_df.group == "TOEFL")].spearman_rho.iloc[0] for key in detector_keys]
college_rho = [correlation_df[(correlation_df.detector == key) & (correlation_df.group == "College")].spearman_rho.iloc[0] for key in detector_keys]
y = np.arange(4)
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.scatter(toefl_rho, y, s=80, color=COLORS["toefl"], label="TOEFL", zorder=3)
ax.scatter(college_rho, y, s=80, color=COLORS["college"], label="College", marker="D", zorder=3)
for i in range(4):
    ax.plot([toefl_rho[i], college_rho[i]], [y[i], y[i]], color="grey", lw=0.8, alpha=0.6, zorder=2)
ax.axvline(0, color="black", lw=0.6, ls="--")
ax.set_yticks(y)
ax.set_yticklabels(detector_labels)
ax.invert_yaxis()
ax.set_xlabel("Spearman's rank correlation (ρ)")
ax.set_title("Perplexity–score associations vary by detector and essay group")
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("figures/fig5_correlations.png", dpi=300, bbox_inches="tight")
plt.close()

os.makedirs("data", exist_ok=True)
with open("data/data_manifest.json", "w", encoding="utf-8") as manifest_file:
    json.dump(
        {
            "source_url": DATA_URL,
            "sha256": dataset_sha256,
            "downloaded_utc": dataset_downloaded_utc,
            "rows_used": len(df),
            "split_counts": {str(k): int(v) for k, v in counts.items()},
        },
        manifest_file,
        indent=2,
    )
    manifest_file.write("\n")

packages = [
    "transformers", "datasets", "torch", "scipy", "scikit-learn", "pandas",
    "numpy", "statsmodels", "matplotlib", "pyarrow", "huggingface-hub",
]
with open("results/run_metadata.json", "w", encoding="utf-8") as metadata_file:
    json.dump(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "device": DEVICE,
            "threshold": 0.5,
            "max_tokens": 512,
            "bootstrap_auc": {"resamples": 1000, "seed": 42},
            "package_versions": {package: version(package) for package in packages},
            "models": model_provenance,
        },
        metadata_file,
        indent=2,
    )
    metadata_file.write("\n")
print("Provenance written to data/data_manifest.json and results/run_metadata.json")
print("Done. Files written to results/, figures/, and data/.")
