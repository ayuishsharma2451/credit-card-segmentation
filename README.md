# Credit Card Spend Segmentation & Customer Profiling

> Customer segmentation using K-Means clustering on behavioural credit card data, delivering actionable business insights for product, risk, and marketing teams.

---

## Business Problem

Financial services companies like American Express, Citi, and HDFC manage millions of credit card customers — but not all customers are the same. A customer who pays their balance in full every month has very different needs (and risks) than one who carries a high revolving balance or relies on cash advances.

**Without segmentation:**
- Marketing sends the same offers to everyone → poor conversion, wasted budget
- Risk teams lack early signals for high-utilisation customers → unexpected defaults
- Product teams can't prioritise features that matter to high-value users

**Goal:** Cluster 5,000 credit card customers into distinct behavioural segments using unsupervised machine learning, and translate each segment into a concrete business action.

---

## 📂 Project Structure

```
credit-card-segmentation/
│
├── src/
│   ├── segmentation.py          # Full ML pipeline (EDA → clustering → profiling)
│   └── analysis_queries.sql     # 10 business SQL queries on segmented data
│
├── outputs/
│   ├── 01_optimal_k.png         # Elbow + Silhouette charts
│   ├── 02_pca_clusters.png      # PCA 2D cluster scatter
│   ├── 03_segment_sizes.png     # Customer count per segment
│   ├── 04_radar_fingerprints.png# Per-segment radar charts
│   ├── 05_segment_heatmap.png   # Feature heatmap across segments
│   ├── 06_purchases_vs_balance.png
│   └── segment_summary.csv      # Final business summary table
│
└── README.md
```

---

## 🗂️ Dataset

**Source:** Synthetic dataset generated to mirror the schema of the [UCI Credit Card Dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) and [Kaggle's Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata).

**Size:** 5,000 customers, 15 behavioural features

| Feature | Description |
|---|---|
| `balance` | Current outstanding balance |
| `purchases` | Total purchases in the period |
| `oneoff_purchases` | Single large purchases |
| `installments_purchases` | Purchases via EMI / instalment |
| `cash_advance` | Cash withdrawn against credit limit |
| `credit_limit` | Approved credit limit |
| `payments` | Amount paid by customer |
| `minimum_payments` | Minimum payment due |
| `purchases_frequency` | How often customer makes purchases (0–1) |
| `tenure` | Months as a cardholder |

**Engineered Features:**
- `balance_to_limit_ratio` — credit utilisation (key risk indicator)
- `payment_to_min_ratio` — how much above minimum the customer pays
- `cash_advance_to_balance` — cash advance dependency
- `monthly_avg_purchase` — normalised spend rate
- Log-transformed versions of all skewed monetary features

---

## 🔧 Methodology

### Step 1 — Exploratory Data Analysis
- Distribution plots for all features
- Correlation heatmap
- Missing value treatment (median imputation for `minimum_payments`, `credit_limit`)

### Step 2 — Feature Engineering
- Log1p transformation on right-skewed monetary features (balance, purchases, cash advance, payments)
- Ratio features to capture relative behaviour independent of absolute amounts
- StandardScaler normalisation before clustering

### Step 3 — Optimal K Selection
Two complementary methods were used to choose the number of clusters:

| Method | Result |
|---|---|
| Elbow Method (Inertia) | Inflection point at k=5 |
| Silhouette Score | Score: **0.27** at k=5 |

**k = 5** was selected, aligning with known archetypes in credit card literature.

### Step 4 — K-Means Clustering
- Algorithm: `sklearn.cluster.KMeans` with `n_init=20`, `random_state=42`
- Dimensionality reduction for visualisation: PCA (2 components, explaining ~52% variance)

### Step 5 — Segment Profiling & Business Interpretation
Each cluster was profiled on all raw features and labelled based on dominant characteristics.

---

## 📊 Results

### Discovered Segments

| Segment | Size | Avg. Spend | Avg. Balance | Utilisation | Revenue Proxy | Risk |
|---|---|---|---|---|---|---|
| 💎 High-Value Transactors | 564 (11.3%) | $7,931 | $3,996 | 38% | $119/customer | 🟡 Medium |
| 💵 Cash Advance Users | 1,951 (39.0%) | $1,864 | $4,354 | 60% | $28/customer | 🟡 Medium |
| 📦 Instalment Shoppers | 1,514 (30.3%) | $4,411 | $1,367 | 23% | $66/customer | 🟢 Low |
| 😴 Dormant Accounts | 971 (19.4%) | $263 | $205 | 5% | $4/customer | 🟢 Low |

> **Revenue proxy** = estimated interchange income at ~1.5% of spend

---

### Key Business Insights

**💎 High-Value Transactors (11% of base, highest revenue)**
- Spend 4× more than the average customer
- Maintain moderate balances — likely pay in full or near-full
- **Action:** Priority retention. Offer premium rewards, Platinum card upgrades, and concierge services. These customers generate the most interchange revenue.

**💵 Cash Advance Users (39% of base — largest segment)**
- Highest average balance ($4,354) but low spend
- Heavily reliant on cash advances (avg $1,434 vs $222 for other segments)
- 60% credit utilisation — elevated default risk
- **Action:** Proactive outreach with balance transfer / personal loan offers. Reduce cash advance dependency. Flag for risk monitoring.

**📦 Instalment Shoppers (30% of base)**
- High spend ($4,411) via EMI / instalments rather than one-off purchases
- Low utilisation and healthy payment behaviour
- **Action:** EMI promotions, merchant partnerships (electronics, travel). Growth segment — high CLV potential.

**😴 Dormant Accounts (19% of base)**
- Near-zero spend and purchases frequency of 0.08
- Many have decent credit limits (avg $5,000) — untapped potential
- **Action:** Win-back campaign. Personalised spend incentive. Consider account closure for very long-term dormant accounts to reduce exposure.

---

### SQL Analysis Highlights

10 production-grade SQL queries in `analysis_queries.sql` covering:
- Segment overview with percentage of base
- Revenue and interest income estimates per segment
- Risk tiering using utilisation + payment behaviour
- Cohort analysis — how spend evolves with tenure
- Dormant win-back candidate identification
- Percentile distribution of spend (window functions)
- Cash advance concentration analysis
- Top customers ranked within each segment (RANK + NTILE)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core analysis language |
| pandas | Data manipulation |
| scikit-learn | K-Means, PCA, StandardScaler, Silhouette Score |
| matplotlib / seaborn | Visualisations |
| SQL (PostgreSQL syntax) | Business aggregations, cohort analysis |
| NumPy | Numerical operations |

---

## ▶️ How to Run

```bash
# Clone the repo
git clone https://github.com/ayuishsharma24541/credit-card-segmentation.git
cd credit-card-segmentation

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# Run the pipeline
python src/segmentation.py

# Outputs saved to /outputs/
```

---

## What I Learnt / Would Do Next

- **Real dataset:** Apply to the actual Kaggle UCI credit card dataset for validation
- **DBSCAN / GMM:** Test density-based clustering to handle outliers better
- **RFM scoring:** Layer a Recency-Frequency-Monetary score on top of cluster labels
- **Churn prediction:** Use segment membership as a feature in a downstream churn model
- **Dashboard:** Build a Streamlit or Tableau dashboard for business stakeholders
- **A/B test design:** Propose a controlled experiment to measure the impact of segment-specific campaigns

---

## Author
Ayuish Sharma  
[LinkedIn](www.linkedin.com/in/ayuish-sharma) | [GitHub](https://github.com/ayuishsharma2451)

*Built as a portfolio project to demonstrate end-to-end data analytics skills in financial services.*
