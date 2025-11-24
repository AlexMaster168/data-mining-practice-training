import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score

iris = load_iris()

print(f"Кількість строк і стовпців: {iris.data.shape}")
print(f"Назви ознак: {iris.feature_names}")

df = pd.DataFrame(iris.data, columns=iris.feature_names)

wcss = []
silhouette_scores = []

for i in range(2, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10)
    kmeans.fit(df)
    wcss.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(df, kmeans.labels_))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(2, 11), wcss, marker='o', linestyle='--')
plt.xlabel('Кількість кластерів')
plt.ylabel('WCSS')
plt.title('Elbow Method')

plt.subplot(1, 2, 2)
plt.plot(range(2, 11), silhouette_scores, marker='o', linestyle='--')
plt.xlabel('Кількість кластерів')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Method')

plt.tight_layout()
plt.show()

optimal_k = silhouette_scores.index(max(silhouette_scores)) + 2
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', max_iter=300, n_init=10)
y_predict = kmeans.fit_predict(df)

df['Cluster'] = y_predict
df['Species'] = iris.target_names[iris.target]

sns.pairplot(df, hue='Species', diag_kind='hist')
plt.show()

sns.pairplot(df, hue='Cluster', diag_kind='hist')
plt.show()

print(f"Оптимальна кількість кластерів за методом ліктя: {wcss.index(min(wcss)) + 2}")
print(f"Оптимальна кількість кластерів за коефіцієнтом силуету: {optimal_k}")
