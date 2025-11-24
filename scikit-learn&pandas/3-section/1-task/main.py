import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

iris = load_iris()

print(f"Кількість строк і стовпців: {iris.data.shape}")
print(f"Назви ознак: {iris.feature_names}")

df = pd.DataFrame(iris.data, columns=iris.feature_names)
print("Кількість прогалин у даних:", df.isnull().sum().sum())

std = StandardScaler()
iris_sc = std.fit_transform(df)
df_sc = pd.DataFrame(iris_sc, columns=iris.feature_names)

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10)
    kmeans.fit(df_sc)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.xlabel('Кількість кластерів')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.show()

kmeans = KMeans(n_clusters=3, init='k-means++', max_iter=300, n_init=10)
y_predict = kmeans.fit_predict(df_sc)

accuracy = sum(y_predict == iris.target) / len(iris.target)
print(f"Точність моделі: {accuracy * 100:.2f}%")

df['Cluster'] = y_predict
df['Species'] = iris.target_names[iris.target]
sns.pairplot(df, hue='Species', diag_kind='hist')
plt.show()

sns.pairplot(df, hue='Cluster', diag_kind='hist')
plt.show()

print("Кластеризація даних на основі алгоритму K-Means із стандартизацією даних показала наступні результати:")
print(f"- Точність моделі: {accuracy * 100:.2f}%")
print("- Датасет містить 3 види квіток ірису (Setosa, Versicolor, Virginica).")
print("- Графіки показують розділення кластерів, що відповідає реальним видам квіток.")
