# Task 5 — Customer Segmentation and Data Story

**VirtualWorks Data Science Internship**

## Dataset and method
This analysis uses the official VirtualWorks synthetic practice files: `online_store_transactions.csv` (29,045 invoice lines) and `customers_profile.csv` (2,400 customers). The transaction period is 1 January–31 December 2025; all 2,400 profile customers are represented in transactions.

RFM uses a snapshot date of **1 January 2026**:
- **Recency:** days since the latest non-return purchase.
- **Frequency:** number of distinct non-return invoices.
- **Monetary:** net transaction value in INR, including negative return adjustments.

Return rows (invoice number begins with R or quantity is negative) are excluded from recency and frequency, while their negative value is retained in monetary value. RFM is log1p-transformed and standardised using StandardScaler.

## Choosing k
K-means was tested for k=2 to 8 (random seed 42; 20 initialisations). **k=3** was selected because it has the highest tested silhouette score (**0.418**). Inertia falls from 4,371.5 at k=2 to 2,633.7 at k=3; silhouette does not improve at k=4 (0.416) and declines for larger k.

| k | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 4,371.5 | 0.347 |
| 3 | 2,633.7 | **0.418** |
| 4 | 1,833.8 | 0.416 |
| 5 | 1,456.5 | 0.384 |
| 6 | 1,274.4 | 0.372 |
| 7 | 1,127.0 | 0.336 |
| 8 | 1,018.5 | 0.328 |

## One-page data story — Three customer groups, three ways to grow

**Headline:** A strong loyal-spender group creates a retention opportunity, while recently acquired and inactive customers need different messages.

The 2,400 customers form three segments. **Cluster 1 — Loyal high spenders** — is the largest group with 1,021 customers (42.5%). It averages 10.05 non-return invoices, net spend of ₹29,763.77 and recency of 74.6 days. **Cluster 0 — At-risk / lapsed customers** — has 999 customers (41.6%); average recency is 222.6 days, frequency is 3.61 invoices and net spend is ₹6,357.27. **Cluster 2 — Recent first-time / low spenders** — has 380 customers (15.8%); average recency is 26.8 days, frequency is 1.64 invoices and net spend is ₹2,849.47.

| Cluster and segment name | Customers | Avg. recency (days) | Avg. frequency (invoices) | Avg. net spend (INR) |
|---|---:|---:|---:|---:|
| 0 — At-risk / lapsed customers | 999 (41.6%) | 222.6 | 3.61 | ₹6,357.27 |
| 1 — Loyal high spenders | 1,021 (42.5%) | 74.6 | 10.05 | ₹29,763.77 |
| 2 — Recent first-time / low spenders | 380 (15.8%) | 26.8 | 1.64 | ₹2,849.47 |

### Three recommendations
1. **Cluster 0:** run a time-limited, low-cost win-back campaign with personalised product reminders. Use a holdout group to check reactivation before scaling.
2. **Cluster 1:** offer tiered loyalty benefits or early access to relevant bundles. Track repeat purchase rate and net revenue to avoid eroding margin.
3. **Cluster 2:** send post-purchase onboarding with complementary product suggestions and a modest second-order incentive. Measure second-purchase conversion.

**Limitations:** The data is synthetic and covers one year, so it may not represent real customers or seasonal changes. K-means is sensitive to feature selection, scaling and k. RFM omits product preference, profit margin, acquisition cost and campaign exposure. Returns are included as negative monetary adjustments but excluded from recency and frequency. Segments are descriptive, not causal; recommendations should be tested with controlled experiments.

## Run the notebook
Open [the notebook](task5_customer_segmentation.ipynb) in Google Colab. Upload both official CSVs from the VirtualWorks Task 5 ZIP when prompted, then choose **Runtime → Run all**. The CSVs are not duplicated in this repository; they are supplied in the official ZIP.
