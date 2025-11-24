import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

iris = load_iris()
X = iris.data
y = iris.target

k = 3
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=k, random_state=42)
y_pred = kmeans.fit_predict(X_scaled)

plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
plt.title('Кластеризация с использованием стандартизации')
plt.xlabel('Довжина чашелистика')
plt.ylabel('Ширина чашелистика')
plt.show()

silhouette_score_scaled = silhouette_score(X_scaled, y_pred)
adjusted_rand_score_scaled = adjusted_rand_score(y, y_pred)

print("Оценка качества кластеризации с использованием стандартизации:")
print("Силуэтный коэффициент:", silhouette_score_scaled)
print("Коэффициент Rand:", adjusted_rand_score_scaled)

# Кластеризация без стандартизации
kmeans_no_scaling = KMeans(n_clusters=k, random_state=42)
y_pred_no_scaling = kmeans_no_scaling.fit_predict(X)

plt.scatter(X[:, 0], X[:, 1], c=y_pred_no_scaling, cmap='viridis')
plt.title('Кластеризация без стандартизации')
plt.xlabel('Довжина чашелистика')
plt.ylabel('Ширина чашелистика')
plt.show()

silhouette_score_no_scaling = silhouette_score(X, y_pred_no_scaling)
adjusted_rand_score_no_scaling = adjusted_rand_score(y, y_pred_no_scaling)

print("\nОценка качества кластеризации без стандартизации:")
print("Силуэтный коэффициент:", silhouette_score_no_scaling)
print("Коэффициент Rand:", adjusted_rand_score_no_scaling)
