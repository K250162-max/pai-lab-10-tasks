
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, _ = make_blobs(
    n_samples=200,
    centers=[[25, 20], [25, 80], [55, 50], [85, 20], [85, 80]],
    cluster_std=6,
    random_state=3
)

inertias = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X)
    inertias.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertias, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()

best_k = 5

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
kmeans.fit(X)

labels = kmeans.labels_
centroids = kmeans.cluster_centers_

plt.figure(figsize=(8, 5))

for i in range(best_k):
    plt.scatter(
        X[labels == i, 0],
        X[labels == i, 1],
        label=f"Cluster {i + 1}"
    )

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    color='black',
    marker='X',
    s=200,
    label='Centroids'
)

plt.xlabel("Annual Income (Thousands)")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.legend()
plt.grid(True)
plt.show()

print("Number of Customers in Each Cluster:")

for i in range(best_k):
    count = np.sum(labels == i)

    print("Cluster", i + 1, ":", count, "customers")

print("\nCentroids and Business Names:")

for i in range(best_k):
    income = centroids[i][0]
    spending = centroids[i][1]

    if income >= 65 and spending >= 50:
        name = "High Income - High Spending"
    elif income >= 65 and spending < 50:
        name = "High Income - Low Spending"
    elif income < 40 and spending >= 50:
        name = "Low Income - High Spending"
    elif income < 40 and spending < 50:
        name = "Low Income - Low Spending"
    else:
        name = "Average Income - Average Spending"

    print("\nCluster", i + 1)
    print("Centroid:", centroids[i])
    print("Business Name:", name)
