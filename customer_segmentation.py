import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def main():
    os.makedirs("outputs", exist_ok=True)
    data = pd.read_csv("customers.csv")
    features = ["Age", "AnnualIncome", "VisitsPerMonth", "AverageSpend"]
    X_scaled = StandardScaler().fit_transform(data[features])

    # Elbow method
    k_values = range(2, 8)
    inertias = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        inertias.append(model.inertia_)

    plt.figure(figsize=(7, 4))
    plt.plot(list(k_values), inertias, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig("outputs/elbow_method.png")
    plt.close()

    # K-Means clustering
    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    data["Cluster"] = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, data["Cluster"])

    profile = data.groupby("Cluster")[features].mean().round(2)
    profile["CustomerCount"] = data.groupby("Cluster").size()
    profile.to_csv("outputs/cluster_profile.csv")
    data.to_csv("outputs/segmented_customers.csv", index=False)

    plt.figure(figsize=(8, 5))
    points = plt.scatter(data["AnnualIncome"], data["AverageSpend"],
                         c=data["Cluster"], cmap="viridis", s=45, alpha=0.8)
    plt.title("Customer Segments")
    plt.xlabel("Annual Income")
    plt.ylabel("Average Spend")
    plt.colorbar(points, label="Cluster")
    plt.tight_layout()
    plt.savefig("outputs/customer_segments.png")
    plt.close()

    print("CUSTOMER SEGMENTATION COMPLETED")
    print("Total customers:", len(data))
    print("Silhouette score: {:.3f}".format(score))
    print(profile)

if __name__ == "__main__":
    main()
