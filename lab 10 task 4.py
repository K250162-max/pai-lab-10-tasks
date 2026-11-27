import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

digits = load_digits()

X = digits.data
y = digits.target

print("Number of Samples:", X.shape[0])
print("Number of Features:", X.shape[1])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca_2 = PCA(n_components=2)
X_2d = pca_2.fit_transform(X_scaled)

plt.figure(figsize=(9, 6))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10', s=15)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Digits Dataset using PCA")
plt.colorbar(label="Digit Label")
plt.show()

pca_95 = PCA(n_components=0.95)
X_pca = pca_95.fit_transform(X_scaled)

print("\nComponents Required for 95% Variance:", pca_95.n_components_)
print("Explained Variance:", np.sum(pca_95.explained_variance_ratio_))

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca, y, test_size=0.20, random_state=42, stratify=y
)

knn_original = KNeighborsClassifier(n_neighbors=5)

start = time.time()
knn_original.fit(X_train, y_train)
original_train_time = time.time() - start

start = time.time()
original_pred = knn_original.predict(X_test)
original_pred_time = time.time() - start

original_accuracy = accuracy_score(y_test, original_pred)

knn_pca = KNeighborsClassifier(n_neighbors=5)

start = time.time()
knn_pca.fit(X_train_pca, y_train_pca)
pca_train_time = time.time() - start

start = time.time()
pca_pred = knn_pca.predict(X_test_pca)
pca_pred_time = time.time() - start

pca_accuracy = accuracy_score(y_test_pca, pca_pred)

print("\nKNN Performance Comparison:")

print("\nOriginal 64 Features:")
print("Accuracy:", original_accuracy)
print("Training Time:", original_train_time)
print("Prediction Time:", original_pred_time)

print("\nPCA Reduced Features:")
print("Accuracy:", pca_accuracy)
print("Training Time:", pca_train_time)
print("Prediction Time:", pca_pred_time)

print("\nComparison Table:")

import pandas as pd

results = pd.DataFrame({
    "Model": ["KNN Original", "KNN PCA"],
    "Accuracy": [original_accuracy, pca_accuracy],
    "Training Time": [original_train_time, pca_train_time],
    "Prediction Time": [original_pred_time, pca_pred_time]
})

print(results.to_string(index=False))
