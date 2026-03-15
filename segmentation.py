"""
Credit Card Spend Segmentation & Customer Profiling
====================================================
End-to-end pipeline: data generation → EDA → feature engineering →
K-Means clustering → segment profiling → business insights.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# ── Aesthetic config ──────────────────────────────────────────────────────────
PALETTE   = ["#1B4F72", "#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]
BG        = "#F7F9FC"
GRID_CLR  = "#E0E6EF"
plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   BG,
    "axes.edgecolor":   "#CCCCCC",
    "axes.grid":        True,
    "grid.color":       GRID_CLR,
    "grid.linewidth":   0.8,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
})

# ─────────────────────────────────────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION  (mirrors UCI Credit Card dataset schema)
# ─────────────────────────────────────────────────────────────────────────────
np.random.seed(42)
N = 5_000

def make_customers(n):
    """Generate realistic credit-card behavioural data for n customers."""

    # --- segment archetypes (we'll verify these emerge from clustering) ---
    seg = np.random.choice(
        ["revolvers", "transactors", "dormant", "big_spenders", "installment_users"],
        p=[0.28, 0.30, 0.18, 0.12, 0.12],
        size=n,
    )

    df = pd.DataFrame({"true_segment": seg})

    # Balance
    df["balance"] = np.where(seg == "revolvers",    np.random.normal(4500,  1200, n),
                    np.where(seg == "transactors",  np.random.normal(800,   400,  n),
                    np.where(seg == "dormant",      np.random.normal(200,   150,  n),
                    np.where(seg == "big_spenders", np.random.normal(6000,  2000, n),
                                                    np.random.normal(2500,  800,  n)))))
    df["balance"] = df["balance"].clip(0)

    # Purchases
    df["purchases"] = np.where(seg == "revolvers",    np.random.normal(1200,  500,  n),
                      np.where(seg == "transactors",  np.random.normal(4500,  1500, n),
                      np.where(seg == "dormant",      np.random.normal(50,    80,   n),
                      np.where(seg == "big_spenders", np.random.normal(9000,  3000, n),
                                                      np.random.normal(2000,  700,  n)))))
    df["purchases"] = df["purchases"].clip(0)

    # One-off vs instalment purchases
    df["oneoff_purchases"]     = df["purchases"] * np.where(seg == "transactors",   0.75,
                                                   np.where(seg == "installment_users", 0.15, 0.50)) \
                                 + np.random.normal(0, 50, n)
    df["installments_purchases"] = (df["purchases"] - df["oneoff_purchases"]).clip(0)

    # Cash advances
    df["cash_advance"] = np.where(seg == "revolvers",   np.random.normal(1800, 700, n),
                         np.where(seg == "dormant",     np.random.normal(100,  80,  n),
                                                        np.random.normal(200,  300, n))).clip(0)

    # Credit limit
    df["credit_limit"] = np.where(seg == "big_spenders", np.random.normal(14000, 3000, n),
                         np.where(seg == "revolvers",    np.random.normal(8000,  2000, n),
                                                         np.random.normal(5000,  2000, n))).clip(1000)

    # Payment behaviour
    df["payments"]         = (df["balance"] * np.random.uniform(0.3, 1.1, n)).clip(0)
    df["minimum_payments"] = (df["balance"] * np.random.uniform(0.02, 0.10, n)).clip(0)

    # Purchase frequency (0-1)
    df["purchases_frequency"] = np.where(seg == "dormant",       np.random.uniform(0.0, 0.15, n),
                                np.where(seg == "transactors",   np.random.uniform(0.75, 1.0, n),
                                np.where(seg == "big_spenders",  np.random.uniform(0.6, 1.0,  n),
                                                                  np.random.uniform(0.3, 0.8,  n))))

    # Tenure (months)
    df["tenure"] = np.random.randint(6, 36, n)

    # Derived features
    df["balance_to_limit_ratio"]     = (df["balance"] / df["credit_limit"]).clip(0, 1)
    df["payment_to_min_ratio"]       = (df["payments"] / (df["minimum_payments"] + 1)).clip(0, 20)
    df["cash_advance_to_balance"]    = (df["cash_advance"] / (df["balance"] + 1)).clip(0, 5)
    df["monthly_avg_purchase"]       = df["purchases"] / df["tenure"]

    # Inject ~3 % nulls to simulate real data
    for col in ["minimum_payments", "credit_limit"]:
        mask = np.random.rand(n) < 0.03
        df.loc[mask, col] = np.nan

    return df

raw = make_customers(N)
print(f"Dataset shape: {raw.shape}")
print(raw.head(3).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA CLEANING & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def clean_and_engineer(df):
    df = df.copy()
    df["minimum_payments"].fillna(df["minimum_payments"].median(), inplace=True)
    df["credit_limit"].fillna(df["credit_limit"].median(), inplace=True)

    # Log-transform skewed features
    skewed = ["balance", "purchases", "cash_advance", "payments", "credit_limit"]
    for col in skewed:
        df[f"log_{col}"] = np.log1p(df[col])

    return df

data = clean_and_engineer(raw)

FEATURES = [
    "log_balance", "log_purchases", "log_cash_advance", "log_payments",
    "balance_to_limit_ratio", "payment_to_min_ratio",
    "cash_advance_to_balance", "purchases_frequency",
    "monthly_avg_purchase", "tenure",
]

X = data[FEATURES].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"\nFeature matrix: {X_scaled.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. OPTIMAL K  (Elbow + Silhouette)
# ─────────────────────────────────────────────────────────────────────────────
inertia, sil_scores, K_range = [], [], range(2, 10)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Optimal Number of Clusters", fontsize=15, fontweight="bold", y=1.01)

axes[0].plot(K_range, inertia, "o-", color=PALETTE[0], lw=2.5)
axes[0].axvline(5, ls="--", color=PALETTE[4], lw=1.5, label="Chosen k=5")
axes[0].set_title("Elbow Method – Inertia")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].legend()

axes[1].plot(K_range, sil_scores, "o-", color=PALETTE[2], lw=2.5)
axes[1].axvline(5, ls="--", color=PALETTE[4], lw=1.5, label="Chosen k=5")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("/home/claude/credit-card-segmentation/outputs/01_optimal_k.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01_optimal_k.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. FINAL MODEL  (k = 5)
# ─────────────────────────────────────────────────────────────────────────────
K = 5
km_final = KMeans(n_clusters=K, random_state=42, n_init=20)
data["cluster"] = km_final.fit_predict(X_scaled)

sil_final = silhouette_score(X_scaled, data["cluster"])
print(f"\nFinal silhouette score (k={K}): {sil_final:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. SEGMENT PROFILING
# ─────────────────────────────────────────────────────────────────────────────
profile_cols = [
    "balance", "purchases", "cash_advance", "payments",
    "credit_limit", "balance_to_limit_ratio", "payment_to_min_ratio",
    "purchases_frequency", "monthly_avg_purchase",
]
profile = data.groupby("cluster")[profile_cols].mean().round(2)

# Label segments based on dominant characteristics
SEGMENT_NAMES = {
    # assigned after inspecting profile means
}

# Auto-label by ranking key metrics
ranks = pd.DataFrame({
    "purchases":    profile["purchases"].rank(),
    "balance":      profile["balance"].rank(),
    "cash_advance": profile["cash_advance"].rank(),
    "frequency":    profile["purchases_frequency"].rank(),
    "payments":     profile["payment_to_min_ratio"].rank(),
})

labels = {}
assigned = set()
for cluster in profile.index:
    r = ranks.loc[cluster]
    if r["purchases"] == K and cluster not in assigned:
        labels[cluster] = "💎 High-Value Transactors"
        assigned.add(cluster)
    elif r["balance"] == K and r["payments"] <= 2 and cluster not in assigned:
        labels[cluster] = "🔄 Revolvers (High Risk)"
        assigned.add(cluster)
    elif r["cash_advance"] == K and cluster not in assigned:
        labels[cluster] = "💵 Cash Advance Users"
        assigned.add(cluster)
    elif r["purchases"] <= 2 and r["frequency"] <= 2 and cluster not in assigned:
        labels[cluster] = "😴 Dormant Accounts"
        assigned.add(cluster)

# Fill remaining
remaining_names = ["📦 Instalment Shoppers", "🌱 Occasional Spenders", "📈 Growing Customers"]
ri = 0
for c in profile.index:
    if c not in labels:
        labels[c] = remaining_names[ri % len(remaining_names)]
        ri += 1

data["segment_name"] = data["cluster"].map(labels)
profile.index = profile.index.map(labels)

print("\nSegment Profiles:")
print(profile.to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

# — 6a. PCA scatter ────────────────────────────────────────────────────────────
pca    = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
data["pca1"] = coords[:, 0]
data["pca2"] = coords[:, 1]

fig, ax = plt.subplots(figsize=(12, 8))
for i, (cid, name) in enumerate(labels.items()):
    mask = data["cluster"] == cid
    ax.scatter(
        data.loc[mask, "pca1"], data.loc[mask, "pca2"],
        c=PALETTE[i % len(PALETTE)], label=name,
        alpha=0.55, s=25, edgecolors="none",
    )
ax.set_title("Customer Segments — PCA Projection", fontsize=14, fontweight="bold")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
plt.tight_layout()
plt.savefig("/home/claude/credit-card-segmentation/outputs/02_pca_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_pca_clusters.png")


# — 6b. Segment size bar chart ────────────────────────────────────────────────
counts = data["segment_name"].value_counts()
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.barh(counts.index, counts.values, color=[PALETTE[i % len(PALETTE)] for i in range(len(counts))], height=0.6)
for bar, val in zip(bars, counts.values):
    ax.text(val + 30, bar.get_y() + bar.get_height()/2,
            f"{val:,}  ({val/N*100:.1f}%)", va="center", fontsize=10)
ax.set_title("Customer Count per Segment", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Customers")
ax.set_xlim(0, counts.max() * 1.20)
plt.tight_layout()
plt.savefig("/home/claude/credit-card-segmentation/outputs/03_segment_sizes.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 03_segment_sizes.png")


# — 6c. Radar chart (segment fingerprint) ─────────────────────────────────────
radar_cols = ["purchases", "balance", "cash_advance",
              "credit_limit", "purchases_frequency", "payment_to_min_ratio"]
radar_data = profile[radar_cols].copy()
# Normalise 0-1
radar_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min() + 1e-9)

angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
angles += angles[:1]
labels_r = [c.replace("_", "\n") for c in radar_cols]

fig, axes = plt.subplots(1, K, figsize=(20, 4), subplot_kw=dict(polar=True))
fig.suptitle("Segment Radar Fingerprints", fontsize=14, fontweight="bold")

for i, (seg_label, row) in enumerate(radar_norm.iterrows()):
    vals = row.tolist() + row.tolist()[:1]
    ax = axes[i]
    ax.plot(angles, vals, color=PALETTE[i % len(PALETTE)], lw=2)
    ax.fill(angles, vals, color=PALETTE[i % len(PALETTE)], alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_r, size=7)
    ax.set_yticklabels([])
    ax.set_title(seg_label.split(" ", 1)[-1], size=8, pad=10, fontweight="bold")

plt.tight_layout()
plt.savefig("/home/claude/credit-card-segmentation/outputs/04_radar_fingerprints.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 04_radar_fingerprints.png")


# — 6d. Heatmap of normalised segment profiles ────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(
    radar_norm.T, annot=True, fmt=".2f",
    cmap="Blues", linewidths=0.5, ax=ax,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Normalised Feature Heatmap by Segment", fontsize=14, fontweight="bold")
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)
plt.tight_layout()
plt.savefig("/home/claude/credit-card-segmentation/outputs/05_segment_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 05_segment_heatmap.png")


# — 6e. Spend vs Balance scatter coloured by segment ─────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))
for i, (cid, name) in enumerate(labels.items()):
    mask = data["cluster"] == cid
    ax.scatter(
        data.loc[mask, "purchases"], data.loc[mask, "balance"],
        c=PALETTE[i % len(PALETTE)], label=name,
        alpha=0.4, s=20, edgecolors="none",
    )
ax.set_title("Purchases vs Balance by Segment", fontsize=14, fontweight="bold")
ax.set_xlabel("Total Purchases ($)")
ax.set_ylabel("Balance ($)")
ax.legend(fontsize=9, framealpha=0.9)
plt.tight_layout()
plt.savefig("/home/claude/credit-card-segmentation/outputs/06_purchases_vs_balance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 06_purchases_vs_balance.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. BUSINESS SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
summary = data.groupby("segment_name").agg(
    customers       = ("cluster", "count"),
    avg_balance     = ("balance", "mean"),
    avg_purchases   = ("purchases", "mean"),
    avg_cash_adv    = ("cash_advance", "mean"),
    avg_credit_lim  = ("credit_limit", "mean"),
    avg_util_ratio  = ("balance_to_limit_ratio", "mean"),
    avg_pay_ratio   = ("payment_to_min_ratio", "mean"),
).round(2)

summary["% of base"]        = (summary["customers"] / N * 100).round(1)
summary["revenue_proxy"]    = (summary["avg_purchases"] * 0.015).round(2)   # ~1.5% interchange
summary["risk_flag"]        = summary["avg_util_ratio"].apply(
    lambda x: "🔴 High" if x > 0.65 else ("🟡 Medium" if x > 0.35 else "🟢 Low"))

summary.to_csv("/home/claude/credit-card-segmentation/outputs/segment_summary.csv")
print("\nBusiness Summary:")
print(summary[["customers", "% of base", "avg_purchases", "avg_balance",
               "avg_util_ratio", "revenue_proxy", "risk_flag"]].to_string())

print("\n✅  All outputs saved to /outputs/")
