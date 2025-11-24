import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data
y = iris.target

print("Розмірність датасету:", X.shape)
print("Кількість пропущених значень у датасеті:", np.isnan(X).sum())
k = 3
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X_scaled)
y_pred = kmeans.labels_

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.title('Ознаки з вірними мітками кластерів')
plt.xlabel('Довжина чашелистика')
plt.ylabel('Ширина чашелистика')

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
plt.title('Ознаки з результатами кластеризації')
plt.xlabel('Довжина чашелистика')
plt.ylabel('Ширина чашелистика')

plt.show()

# Кластеризація даних без стандартизації
kmeans_no_scaling = KMeans(n_clusters=k, random_state=42)
kmeans_no_scaling.fit(X)
y_pred_no_scaling = kmeans_no_scaling.labels_
plt.figure(figsize=(12, 4))

plt.scatter(X[:, 0], X[:, 1], c=y_pred_no_scaling, cmap='viridis')
plt.title('Ознаки з результатами кластеризації без стандартизації')
plt.xlabel('Довжина чашелистика')
plt.ylabel('Ширина чашелистика')

plt.show()


from sklearn.metrics import silhouette_score, adjusted_rand_score

# Оцінка точності зі стандартизацією даних
silhouette_score_scaled = silhouette_score(X_scaled, y_pred)
adjusted_rand_score_scaled = adjusted_rand_score(y, y_pred)

print("Оцінка точності зі стандартизацією даних:")
print("Силуетна оцінка:", silhouette_score_scaled)
print("Виправлена оцінка Rand:", adjusted_rand_score_scaled)

# Оцінка точності без стандартизації даних
silhouette_score_no_scaling = silhouette_score(X, y_pred_no_scaling)
adjusted_rand_score_no_scaling = adjusted_rand_score(y, y_pred_no_scaling)

print("\nОцінка точності без стандартизацією даних:")
print("Силуетна оцінка:", silhouette_score_no_scaling)
print("Виправлена оцінка Rand:", adjusted_rand_score_no_scaling)
