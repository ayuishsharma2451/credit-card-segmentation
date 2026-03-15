-- ============================================================
-- Credit Card Spend Segmentation — SQL Analysis Layer
-- Author : [Your Name]
-- Purpose: Business-level aggregations & cohort analysis
--          to complement the Python clustering pipeline.
-- ============================================================


-- ── 0. Schema assumption ─────────────────────────────────────────────────────
-- TABLE: cc_customers
-- Columns: customer_id, segment_name, balance, purchases,
--          cash_advance, payments, minimum_payments, credit_limit,
--          purchases_frequency, tenure, balance_to_limit_ratio,
--          payment_to_min_ratio, monthly_avg_purchase


-- ── 1. Segment overview ──────────────────────────────────────────────────────
-- Quick business summary of each segment
SELECT
    segment_name,
    COUNT(*)                                 AS customer_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2)  AS pct_of_base,
    ROUND(AVG(balance), 2)                   AS avg_balance,
    ROUND(AVG(purchases), 2)                 AS avg_purchases,
    ROUND(AVG(cash_advance), 2)              AS avg_cash_advance,
    ROUND(AVG(credit_limit), 2)              AS avg_credit_limit,
    ROUND(AVG(balance_to_limit_ratio), 3)    AS avg_utilisation,
    ROUND(AVG(payment_to_min_ratio), 2)      AS avg_pay_ratio
FROM cc_customers
GROUP BY segment_name
ORDER BY avg_purchases DESC;


-- ── 2. Revenue proxy per segment ─────────────────────────────────────────────
-- Interchange revenue estimate (~1.5% of spend) + interest income proxy
SELECT
    segment_name,
    COUNT(*)                                         AS customers,
    ROUND(SUM(purchases), 2)                         AS total_spend,
    ROUND(SUM(purchases) * 0.015, 2)                 AS interchange_revenue_est,
    ROUND(SUM(balance * 0.20 / 12), 2)               AS monthly_interest_income_est,
    ROUND(SUM(purchases * 0.015) +
          SUM(balance * 0.20 / 12), 2)               AS total_revenue_est
FROM cc_customers
GROUP BY segment_name
ORDER BY total_revenue_est DESC;


-- ── 3. Risk segmentation ─────────────────────────────────────────────────────
-- Flag customers by utilisation and payment behaviour
SELECT
    customer_id,
    segment_name,
    balance,
    credit_limit,
    ROUND(balance_to_limit_ratio, 3)  AS util_ratio,
    payment_to_min_ratio,
    CASE
        WHEN balance_to_limit_ratio > 0.80 AND payment_to_min_ratio < 1.5
            THEN 'HIGH RISK — Near Limit & Low Payment'
        WHEN balance_to_limit_ratio > 0.60
            THEN 'MEDIUM RISK — High Utilisation'
        WHEN cash_advance > purchases * 0.5
            THEN 'WATCH — Cash Advance Dependent'
        ELSE 'LOW RISK'
    END  AS risk_category
FROM cc_customers
ORDER BY util_ratio DESC;


-- ── 4. Cohort analysis — Spend by tenure bucket ──────────────────────────────
-- How does spend behaviour change as customers age?
SELECT
    segment_name,
    CASE
        WHEN tenure BETWEEN 1  AND 6  THEN '0–6 months'
        WHEN tenure BETWEEN 7  AND 12 THEN '7–12 months'
        WHEN tenure BETWEEN 13 AND 24 THEN '13–24 months'
        ELSE '25+ months'
    END                                 AS tenure_bucket,
    COUNT(*)                            AS customers,
    ROUND(AVG(purchases), 2)            AS avg_purchases,
    ROUND(AVG(balance), 2)              AS avg_balance,
    ROUND(AVG(balance_to_limit_ratio), 3) AS avg_utilisation
FROM cc_customers
GROUP BY segment_name, tenure_bucket
ORDER BY segment_name, MIN(tenure);


-- ── 5. Dormant account win-back candidates ───────────────────────────────────
-- Identify dormant customers with high credit limits (upsell potential)
SELECT
    customer_id,
    credit_limit,
    tenure,
    purchases,
    balance,
    'Win-back candidate' AS action_flag
FROM cc_customers
WHERE segment_name LIKE '%Dormant%'
  AND credit_limit > 5000
  AND tenure > 12
ORDER BY credit_limit DESC
LIMIT 100;


-- ── 6. High-value customer deep-dive ─────────────────────────────────────────
-- Percentile distribution of spend among High-Value Transactors
SELECT
    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY purchases) AS p25_spend,
    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY purchases) AS median_spend,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY purchases) AS p75_spend,
    PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY purchases) AS p90_spend,
    ROUND(AVG(purchases), 2)                                 AS avg_spend,
    ROUND(STDDEV(purchases), 2)                              AS stddev_spend
FROM cc_customers
WHERE segment_name LIKE '%High-Value%';


-- ── 7. Cash advance concentration ────────────────────────────────────────────
-- What share of total cash advance comes from each segment?
SELECT
    segment_name,
    ROUND(SUM(cash_advance), 2)          AS total_cash_advance,
    ROUND(
        SUM(cash_advance) * 100.0 /
        SUM(SUM(cash_advance)) OVER (),
    2)                                   AS pct_of_total_cash_advance
FROM cc_customers
GROUP BY segment_name
ORDER BY total_cash_advance DESC;


-- ── 8. Window function — Rank customers within each segment by spend ─────────
SELECT
    customer_id,
    segment_name,
    purchases,
    balance,
    RANK() OVER (PARTITION BY segment_name ORDER BY purchases DESC)  AS spend_rank,
    NTILE(4) OVER (PARTITION BY segment_name ORDER BY purchases DESC) AS spend_quartile
FROM cc_customers
QUALIFY spend_rank <= 10   -- top 10 per segment
ORDER BY segment_name, spend_rank;


-- ── 9. Month-over-month spend trend (if date column exists) ──────────────────
-- Uncomment if your dataset has a transaction_date column
/*
SELECT
    DATE_TRUNC('month', transaction_date)  AS month,
    segment_name,
    ROUND(SUM(purchases), 2)               AS total_spend,
    ROUND(SUM(purchases) - LAG(SUM(purchases)) OVER
         (PARTITION BY segment_name ORDER BY DATE_TRUNC('month', transaction_date)), 2)
                                           AS mom_change
FROM cc_customers
GROUP BY 1, 2
ORDER BY 2, 1;
*/


-- ── 10. Business action mapping ───────────────────────────────────────────────
SELECT
    segment_name,
    COUNT(*) AS customers,
    CASE segment_name
        WHEN '💎 High-Value Transactors'  THEN 'Offer premium rewards; upsell Platinum card'
        WHEN '🔄 Revolvers (High Risk)'   THEN 'Proactive credit counselling; balance transfer offers'
        WHEN '💵 Cash Advance Users'       THEN 'Promote personal loan products; reduce cash advance reliance'
        WHEN '😴 Dormant Accounts'         THEN 'Win-back campaign; targeted spend incentive offer'
        WHEN '📦 Instalment Shoppers'      THEN 'EMI promotions; merchant partnerships'
        ELSE                                    'Monitor & nurture'
    END  AS recommended_action
FROM cc_customers
GROUP BY segment_name
ORDER BY customers DESC;
