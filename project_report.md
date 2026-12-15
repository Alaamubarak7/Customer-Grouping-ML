# Customer Grouping Using RFM and Clustering

**Machine Learning Course Project**  
Helwan National University - Faculty of Computers and Information Technology  
Academic Year 2026/2027 - Fall Semester

**Team members:** Six Data Science students; see Section 11 for names, IDs, and lead technical areas.

## Abstract

This project applies unsupervised learning to transaction records from an online retailer. We cleaned the transaction data, aggregated purchases into customer-level Recency, Frequency, and Monetary (RFM) features, reduced feature skew using `log1p`, and standardized the features. We compared K-Means, Agglomerative Clustering, DBSCAN, and Gaussian Mixture Models (GMM) using internal clustering metrics and inspected the resulting groups in the original RFM units. DBSCAN achieved the strongest internal scores for one parameter setting, but assigned nearly all customers to a single cluster and isolated only a handful of customers. K-Means with two clusters produced a usable broad segmentation, while GMM with nine components offered finer customer profiles with weaker geometric separation scores.

## 1. Problem definition

The goal is to group customers with similar purchasing behavior without predefined customer labels. The business purpose is to help a retailer consider different engagement strategies for different customer groups. This is an unsupervised clustering task, so there is no ground-truth target column and classification accuracy is not an appropriate metric.

## 2. Dataset

We use the UCI Online Retail dataset, a transaction-level dataset for a UK-based online retailer. It contains 541,909 records and eight columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, and `Country`. The observed period in our file is 1 December 2010 through 9 December 2011. Each row represents a product line on an invoice, not one complete customer record.

The dataset contains missing customer IDs and descriptions, duplicate rows, cancellation invoices, returns, and highly skewed customer spending. These properties require cleaning and aggregation before modeling.

**Dataset reference:** Chen, D. (2015). *Online Retail*. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. Dataset page: https://archive.ics.uci.edu/dataset/352/online-retail.

## 3. Data cleaning and preparation

The raw workbook contained 541,909 transaction rows. The notebook recorded 5,268 exact duplicate rows, 135,080 rows without a `CustomerID`, 9,288 cancellation rows identified by invoice numbers beginning with `C`, 10,624 rows with non-positive quantity, and 2,517 rows with non-positive unit price. These diagnostic counts overlap and should not be summed.

We applied the following rules in sequence:

| Step | Rows remaining | Decision |
|---|---:|---|
| Raw transactions | 541,909 | Original source data |
| Remove exact duplicates | 536,641 | Avoid counting identical records more than once |
| Require a customer ID | 401,604 | Anonymous transactions cannot be assigned to a customer segment |
| Remove cancellation invoices | 392,732 | Exclude cancellation records from completed purchases |
| Keep positive quantity and unit price | 392,692 | Exclude returns/corrections and non-positive sales from the core RFM table |

The source workbook was preserved. For each remaining line, we calculated `LineTotal = Quantity × UnitPrice`. The resulting purchase table has 392,692 rows, 4,338 customers, and £8,887,208.89 in positive line totals. Returned/cancelled transactions and anonymous purchases are excluded from the core customer segments, which is noted as a limitation in Section 10.

Rows without `CustomerID` were excluded because they cannot be grouped by customer. Missing product descriptions were not imputed because product description is not used in the RFM feature set. Since this is unlabeled clustering, class balancing does not apply; we selected numeric RFM features, so categorical encoding was not needed.

## 4. Customer feature engineering

We aggregated the cleaned transaction rows into one row per customer:

- **Recency:** days between the customer's last purchase and the reference date, 10 December 2011. Lower values mean a more recent purchase.
- **Frequency:** number of distinct invoices.
- **Monetary:** sum of the customer's positive `LineTotal` values in GBP.

The RFM table contains 4,338 customers. Its medians are 51 days for Recency, 2 invoices for Frequency, and £668.57 for Monetary. Monetary and Frequency have long right tails; the mean Monetary value (£2,048.69) is much higher than its median, and the maximum is £280,206.02.

## 5. Feature transformation and scaling

We applied `log1p(x) = log(1 + x)` to the three positive RFM features, then used `StandardScaler` so each feature has approximately zero mean and unit standard deviation. This reduces the effect of the long-tailed distributions and prevents GBP values from dominating distance calculations solely because they use a larger numeric scale. We retained high-spend customers rather than deleting them as outliers.

| Feature | Skew before `log1p` | Skew after `log1p` |
|---|---:|---:|
| Recency | 1.246 | -0.327 |
| Frequency | 12.067 | 1.209 |
| Monetary | 19.339 | 0.397 |

## 6. Models and evaluation

We evaluated internal clustering quality with:

- **Silhouette Score:** higher values generally indicate more compact, separated clusters.
- **Davies-Bouldin Index:** lower values generally indicate more compact, distinct clusters.
- **Cluster sizes and assignment coverage:** included to assess whether a high score creates useful segments or isolates only a few customers.

There are no predefined labels in this task, so we did not use Accuracy, Precision, Recall, or ROC-AUC.

### 6.1 K-Means parameter search

We used `GridSearchCV` to compare `n_clusters` from 2 through 10 with a custom validation scorer based on Silhouette Score. Across three validation folds, two clusters had the best mean score: 0.4375 (standard deviation 0.0018). The refitted two-cluster model's full-data Silhouette Score was 0.4267 and its Davies-Bouldin Index was 0.8913.

### 6.2 Candidate model comparison

| Model and settings | Clusters | Assigned customers | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|---:|
| DBSCAN (`eps=0.6`, `min_samples=5`) | 2 plus noise | 99.17% | 0.5506 | 0.3511 |
| Agglomerative (2 clusters, average linkage) | 2 | 100% | 0.4790 | 0.6563 |
| K-Means (`k=2`) | 2 | 100% | 0.4267 | 0.8913 |
| GMM (9 components, lowest BIC) | 9 | 100% | 0.1148 | 2.7688 |

DBSCAN's two non-noise groups contain 4,295 and 7 customers; 36 customers (0.83%) are labeled noise. Although this setting has the best internal scores, the seven-customer cluster is too small to serve as one of two general marketing segments, while 99.01% of customers remain in the other group. Other DBSCAN settings frequently produced only one cluster and could not receive these metrics.

Agglomerative average linkage created a small group of 247 customers (5.69%) and a larger group of 4,091 (94.31%). This is useful for examining a high-value niche, but less balanced for broad segmentation.

### 6.3 Gaussian Mixture Model

We compared GMM models with 2 through 10 components. The model with 9 components had the lowest BIC (-7,776.62) and AIC (-8,344.01) in that search. These criteria compare probabilistic model fit while accounting for model complexity; they do not measure geometric separation or business usefulness. For the 9-component assignment, Silhouette was 0.1148 and Davies-Bouldin was 2.7688, both weaker than the 2-cluster K-Means scores. GMM's `predict_proba` output is also saved, so each customer retains a membership probability for every component in addition to the most likely component label.

## 7. Selected model and customer profiles

We selected K-Means with two clusters as the primary broad segmentation because both groups are large enough to profile and differ clearly in Recency, Frequency, and Monetary. We also keep GMM as a secondary view for finer customer profiles.

| Segment description | Customers | Share | Median Recency | Median Frequency | Median Monetary |
|---|---:|---:|---:|---:|---:|
| Recent, frequent, higher-spend shoppers | 1,668 | 38.45% | 17 days | 6 invoices | £2,058.17 |
| Occasional, lower-spend, less-recent shoppers | 2,670 | 61.55% | 96 days | 1 invoice | £362.01 |

The names summarize observed behavior in this dataset. They are not source labels, evidence of customer loyalty, or predictions that a customer will leave.

GMM selected nine components by BIC. Their profiles below use median RFM values; Recency is measured in days, Frequency in invoices, and Monetary in GBP.

| GMM component | Customers | Median Recency | Median Frequency | Median Monetary |
|---:|---:|---:|---:|---:|
| 0 | 506 | 46.5 days | 3 invoices | £825.19 |
| 1 | 394 | 19 days | 7 invoices | £2,159.22 |
| 2 | 834 | 63 days | 2 invoices | £546.27 |
| 3 | 412 | 11 days | 12 invoices | £4,029.31 |
| 4 | 821 | 57 days | 1 invoice | £297.00 |
| 5 | 242 | 28 days | 5 invoices | £1,566.61 |
| 6 | 388 | 33 days | 4 invoices | £1,154.05 |
| 7 | 70 | 5 days | 33 invoices | £27,498.04 |
| 8 | 671 | 268 days | 1 invoice | £226.21 |

These groups include a very active high-spend profile (component 7) and a long-inactive low-spend profile (component 8). Component numbers are model labels, not rankings. The smaller components should be reviewed before using them to target campaigns.

## 8. Suggested business use

- For recent, frequent, higher-spend shoppers, the retailer could test loyalty benefits or relevant product recommendations. Discounts should be tested rather than assumed necessary.
- For occasional, lower-spend, less-recent shoppers, the retailer could test a reminder or a modest reactivation offer and measure response before scaling it.

These are hypotheses based on historical purchasing patterns. This project did not run controlled marketing experiments and cannot claim the actions cause increased sales.

## 9. Optional app bonus

We added a small Tkinter desktop interface at `src/customer_segment_app.py`. After the first four notebooks generate the processed RFM files, the user enters Recency, Frequency, and Monetary values. The app applies the same `log1p` transformation and StandardScaler fit used for the project, predicts one of the two K-Means segments, and shows that group's median RFM profile for reference.

Run it from the project root with:

```powershell
python src/customer_segment_app.py
```

We manually launched the app from the project virtual environment and checked two examples. Inputs of 30 days, 4 invoices, and £1,000 returned the “Recent, frequent, higher-spend shoppers” segment. Inputs of 96 days, 1 invoice, and £362 returned the “Occasional, lower-spend, less-recent shoppers” segment. The displayed profiles matched the corresponding project medians; these demonstrations confirm the interface flow, not predictive accuracy.

## 10. Limitations

1. The data covers approximately one year and is historical; customer behavior may change over time.
2. Anonymous purchases without `CustomerID` were excluded from customer-level analysis.
3. Cancellation and non-positive purchase rows were excluded from the core RFM features; returns are not modeled as a separate customer behavior feature.
4. RFM omits product preferences, customer geography, and other potentially useful signals.
5. Internal clustering scores do not establish that segments are commercially useful; business interpretation and future validation are necessary.
6. Cluster numbers are arbitrary and can switch between runs. Segment descriptions should be assigned from group profiles, not from the numeric ID alone.
7. Within hierarchical clustering, this project implements Agglomerative Hierarchical Clustering rather than the top-down Divisive strategy.

## 11. Team work split and individual discussion

The technical work is divided into six connected packages with a clear output and discussion focus for each member. Each member should prepare and explain their assigned package; the report, presentation, and final review are shared by the whole team.

| Member | Student ID | Assigned technical work | Output and individual discussion focus |
|---|---:|---|---|
| علاء مبارك عبدالرحيم احمد | 931240213 | Customer RFM features (Notebook 03) and preprocessing/scaling (Notebook 04) | Recency, Frequency, Monetary definitions, reference date, log1p transformation, and StandardScaler |
| ياسمين عماد الدين محمد عطيه | 931260011 | Transaction cleaning (Notebook 02) and data-quality checks | Missing customer IDs, duplicates, cancellations, non-positive rows, and the row counts after each cleaning step |
| هاجر هاني محمد شكري | 931260012 | Data understanding (Notebook 01), final segment naming/export (Notebook 07), and end-to-end output/reproducibility check | Dataset structure and limitations; how the final labels are assigned and how to verify the saved outputs |
| هنا محمد الجميل ابو الحسن | 931260013 | K-Means tuning, GridSearchCV, Elbow analysis (Notebook 05), and K-Means cluster profiling (Notebook 06) | Why K=2 was selected; how the primary clusters differ in their original RFM values |
| محمد اشرف جوده | 931240297 | DBSCAN and Agglomerative comparisons (Notebook 05) | Parameter choices, cluster sizes, Silhouette/DBI results, and why a high score alone did not make DBSCAN the primary model |
| ماجد ماهر نجيب | 931230224 | GMM component search and probability outputs; Tkinter demo app | BIC/AIC selection, soft membership probabilities, the app flow, and its two manual examples |

The packages are balanced around comparable effort: data understanding is paired with final export and output validation; cleaning includes data-quality checks; RFM creation is paired with preprocessing; and each model package includes tuning or evaluation plus a clear oral explanation. Everyone should still understand the full pipeline and jointly review the report and presentation. Each member should run or review their assigned outputs before presenting that work as their contribution.

## 12. Conclusion

The project converted 541,909 retail transaction rows into 4,338 customer-level RFM records and compared four clustering approaches. K-Means with two clusters is the primary choice for broad customer grouping because it yields two interpretable segments with substantial membership and better separation scores than GMM. GMM adds a more detailed nine-profile view selected by BIC, while DBSCAN's high Silhouette score came from an imbalanced split unsuitable for broad segmentation.
