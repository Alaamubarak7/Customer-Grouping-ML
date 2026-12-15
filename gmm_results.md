# GMM Results Addendum — Customer Grouping

## Method

Gaussian Mixture Models (GMM) were fitted to the customer-level RFM features
(Recency, Frequency, Monetary) after the same `log1p` transformation and
standardization used for clustering. Component counts from 2 through 10 were
compared. The model with the lowest Bayesian Information Criterion (BIC) in
that search used 9 components. The saved customer file includes both the most
likely component (`GMM_Cluster`) and one membership-probability column per
component (`GMM_Probability_0` through `GMM_Probability_8`).

## Nine-component customer profiles

Values below are medians. Recency is in days; Frequency is the number of
invoices; Monetary is total spend in the dataset's currency (GBP).

| GMM component | Customers | Recency | Frequency | Monetary (£) | Suggested interpretation |
|---:|---:|---:|---:|---:|---|
| 0 | 506 | 46.5 | 3 | 825.19 | Moderate activity and spend |
| 1 | 394 | 19 | 7 | 2,159.22 | Recent, frequent, high spend |
| 2 | 834 | 63 | 2 | 546.27 | Occasional, lower spend |
| 3 | 412 | 11 | 12 | 4,029.31 | Very recent, frequent, high spend |
| 4 | 821 | 57 | 1 | 297.00 | One invoice, low spend |
| 5 | 242 | 28 | 5 | 1,566.61 | Regular, medium-to-high spend |
| 6 | 388 | 33 | 4 | 1,154.05 | Regular, moderate spend |
| 7 | 70 | 5 | 33 | 27,498.04 | Very high-value, highly active |
| 8 | 671 | 268 | 1 | 226.21 | Long-inactive, low spend |

These labels summarize the median RFM behavior of each component in the 2010–2011 dataset.

## Model interpretation

The 9-component GMM has useful profile detail and no empty cluster; the
smallest component has 70 customers. Its selection by BIC indicates the
strongest penalized likelihood among the tested component counts, not the
best geometric separation. Across the tested GMM values, Silhouette declined
and Davies–Bouldin increased as the component count grew. At 9 components,
those internal separation metrics were weaker than the project's 2-cluster
K-Means result (Silhouette approximately 0.427 and Davies–Bouldin
approximately 0.891).

Therefore, K-Means remains the primary model for broad, well-separated segments, while GMM serves as a secondary view when finer-grained customer profiles and membership probabilities are useful.

## Output files

- `reports/model_extension/gmm_comparison.csv`: GMM metrics by component count.
- `reports/model_extension/kmeans_elbow_wcss.csv` and
  `reports/model_extension/kmeans_elbow_wcss.png`: K-Means inertia values and
  Elbow chart. WCSS/Inertia is a K-Means diagnostic, not a GMM metric.
- `reports/model_extension/customer_groups_gmm.csv`: customer RFM records,
  most likely GMM component, and component membership probabilities.
- `reports/model_extension/gmm_cluster_profiles.csv`: cluster sizes and RFM
  medians.
