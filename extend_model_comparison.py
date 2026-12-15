"""Extend the Customer Grouping comparison with GMM and a K-Means elbow plot.

Run from the project root after notebooks 01–04 have created the processed RFM CSV:
    python src/extend_model_comparison.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RFM_PATH = ROOT / "data" / "processed" / "customer_rfm.csv"
RESULTS_DIR = ROOT / "reports" / "model_extension"
FEATURES = ["Recency", "Frequency", "Monetary"]
K_VALUES = range(2, 11)


def plot_elbow(k_values, inertias, output_path: Path) -> None:
    """Save the K-Means WCSS elbow curve."""
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), inertias, marker="o")
    plt.xticks(list(k_values))
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("WCSS / K-Means inertia")
    plt.title("K-Means Elbow Method")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    if not RFM_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {RFM_PATH}. Run notebooks 01-04 first to generate customer_rfm.csv."
        )

    frame = pd.read_csv(RFM_PATH)
    frame.columns = [str(c).strip() for c in frame.columns]
    frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = frame[FEATURES].notna().all(axis=1) & (frame[FEATURES] >= 0).all(axis=1)
    frame = frame.loc[valid].copy().reset_index(drop=True)

    # Reduce right-skewness with log1p, then standardize so Monetary does not dominate.
    X = np.log1p(frame[FEATURES].to_numpy(dtype=float))
    X = StandardScaler().fit_transform(X)

    rows = []
    gmm_models = []
    for k in K_VALUES:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=5,
            random_state=42,
            reg_covar=1e-6,
        )
        labels = gmm.fit_predict(X)
        n_clusters = np.unique(labels).size
        rows.append({
            "Model": "GMM",
            "Components": k,
            "Silhouette": silhouette_score(X, labels) if 1 < n_clusters < len(X) else np.nan,
            "Davies_Bouldin": davies_bouldin_score(X, labels) if 1 < n_clusters < len(X) else np.nan,
            "BIC": gmm.bic(X),
            "AIC": gmm.aic(X),
            "WCSS_Inertia": np.nan,
        })
        gmm_models.append(gmm)

    # K-Means inertia (WCSS) is tracked separately for the elbow plot.
    inertias = []
    for k in K_VALUES:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        inertias.append(float(km.inertia_))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "gmm_comparison.csv", index=False)
    pd.DataFrame({"K": list(K_VALUES), "WCSS_Inertia": inertias}).to_csv(
        RESULTS_DIR / "kmeans_elbow_wcss.csv", index=False
    )

    best_index = int(np.argmin([model.bic(X) for model in gmm_models]))
    best_gmm = gmm_models[best_index]
    frame["GMM_Cluster"] = best_gmm.predict(X)
    probabilities = best_gmm.predict_proba(X)
    for component in range(probabilities.shape[1]):
        frame[f"GMM_Probability_{component}"] = probabilities[:, component]
    frame.to_csv(RESULTS_DIR / "customer_groups_gmm.csv", index=False)

    profiles = frame.groupby("GMM_Cluster")[FEATURES].median()
    profiles.insert(0, "Customers", frame.groupby("GMM_Cluster").size())
    profiles.to_csv(RESULTS_DIR / "gmm_cluster_profiles.csv")

    plot_elbow(K_VALUES, inertias, RESULTS_DIR / "kmeans_elbow_wcss.png")

    print(f"RFM input: {RFM_PATH.relative_to(ROOT)}")
    print(f"Customers used: {len(frame):,}")
    print(f"Best GMM component count by BIC: {best_index + 2}")
    print(f"Outputs saved under: {RESULTS_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
