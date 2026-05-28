"""
Customer segmentation using K-Means clustering on RFM features.

RFM (Recency, Frequency, Monetary) is the industry-standard framework
for understanding customer behavior. Three numbers capture everything:
  R = How recently did they buy? (lower = better)
  F = How often do they buy?    (higher = better)
  M = How much do they spend?   (higher = better)

K-Means groups customers into K clusters by minimizing within-cluster variance.
We use the elbow method to pick K automatically.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR    = Path(__file__).parent.parent / "data" / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_rfm() -> pd.DataFrame:
    path = PROCESSED_DIR / "customer_rfm.csv"
    if not path.exists():
        raise FileNotFoundError("Run processing/spark_etl.py first.")
    return pd.read_csv(path)


def train_segmentation(n_clusters: int = 4) -> dict:
    """
    Train K-Means on RFM features and return cluster assignments + metrics.

    Steps:
    1. Load RFM data
    2. Scale features (K-Means is distance-based — scale matters!)
    3. Fit K-Means
    4. Assign cluster labels back to customers
    5. Profile each cluster

    Returns a dict with the model, scaler, labels, and cluster profiles.
    """
    rfm = load_rfm()
    features = ["recency", "frequency", "monetary", "avg_order_value", "category_diversity"]
    X = rfm[features].fillna(0)

    # StandardScaler: transforms each feature to mean=0, std=1
    # WHY: recency might be 0-365 days; monetary might be 0-50000.
    # Without scaling, monetary would dominate the distance calculation.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow method: try K=2..8, pick the K where inertia stops dropping fast
    inertias = []
    sil_scores = []
    K_range = range(2, 9)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    # Use silhouette score to pick best K automatically
    best_k = list(K_range)[np.argmax(sil_scores)]
    print(f"  Best K by silhouette: {best_k} (score={max(sil_scores):.3f})")

    # Train final model
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    rfm["cluster"] = labels
    silhouette = silhouette_score(X_scaled, labels)

    # Profile each cluster: what makes it distinct?
    profile = (
        rfm.groupby("cluster")[features]
        .mean()
        .round(2)
    )
    profile["size"] = rfm.groupby("cluster").size()
    profile["pct"]  = (profile["size"] / len(rfm) * 100).round(1)

    # Name clusters by their RFM characteristics
    cluster_names = _name_clusters(profile, features)
    rfm["cluster_name"] = rfm["cluster"].map(cluster_names)

    print("\nCluster Profiles:")
    print(profile.to_string())
    print("\nCluster Names:")
    for cid, name in cluster_names.items():
        print(f"  Cluster {cid}: {name}")

    # Save model and results
    joblib.dump(kmeans, MODELS_DIR / "kmeans_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "rfm_scaler.pkl")
    rfm.to_csv(PROCESSED_DIR / "customer_segments.csv", index=False)

    return {
        "model":          kmeans,
        "scaler":         scaler,
        "rfm_with_labels": rfm,
        "profile":        profile,
        "cluster_names":  cluster_names,
        "silhouette":     silhouette,
        "best_k":         best_k,
        "inertias":       inertias,
        "sil_scores":     sil_scores,
    }


def _name_clusters(profile: pd.DataFrame, features: list) -> dict:
    """Auto-name clusters based on their relative RFM rankings."""
    names = {}
    # Low recency (recent buyers) + high frequency + high monetary = Champions
    for cid, row in profile.iterrows():
        if row["monetary"] > profile["monetary"].median() and row["frequency"] > profile["frequency"].median():
            if row["recency"] < profile["recency"].median():
                names[cid] = "Champions"
            else:
                names[cid] = "Loyal Customers"
        elif row["recency"] > profile["recency"].quantile(0.75):
            names[cid] = "At-Risk Customers"
        else:
            names[cid] = "Potential Loyalists"
    return names


def predict_segment(customer_features: dict) -> dict:
    """Predict cluster for a new customer given their RFM values."""
    model  = joblib.load(MODELS_DIR / "kmeans_model.pkl")
    scaler = joblib.load(MODELS_DIR / "rfm_scaler.pkl")

    features = ["recency", "frequency", "monetary", "avg_order_value", "category_diversity"]
    X = np.array([[customer_features.get(f, 0) for f in features]])
    X_scaled = scaler.transform(X)
    cluster = int(model.predict(X_scaled)[0])

    segments_df = pd.read_csv(Path(__file__).parent.parent / "data" / "processed" / "customer_segments.csv")
    name = segments_df[segments_df["cluster"] == cluster]["cluster_name"].iloc[0] \
           if not segments_df.empty else "Unknown"

    return {"cluster": cluster, "cluster_name": name}


if __name__ == "__main__":
    print("Training customer segmentation model...")
    result = train_segmentation()
    print(f"\nSilhouette score: {result['silhouette']:.4f}")
    print("Model saved to data/models/")
