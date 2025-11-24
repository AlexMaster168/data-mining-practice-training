import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt

iris = load_iris()
iris_df = pd.DataFrame(data=np.c_[iris['data'], iris['target']],
                       columns=iris['feature_names'] + ['target'])

print("Кількість рядків та колонок в датасеті:", iris_df.shape)
print("Назви ознак:", iris_df.columns)
print("Чи є прогалини у даних:", iris_df.isnull().sum().any())

X = iris_df.drop('target', axis=1)
y = iris_df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier.fit(X_train, y_train)

y_pred_dt = dt_classifier.predict(X_test)
accuracy_dt = accuracy_score(y_test, y_pred_dt)
print("Точність моделі Decision Tree:", accuracy_dt)

conf_matrix_dt = confusion_matrix(y_test, y_pred_dt)
print("Матриця помилок для Decision Tree:")
print(conf_matrix_dt)

plt.figure(figsize=(12, 8))
plot_tree(dt_classifier, filled=True, feature_names=X.columns, class_names=iris.target_names)
plt.show()

new_object = [[5.1, 3.5, 1.4, 0.2]]
prediction_dt = dt_classifier.predict(new_object)
print("Класифікація нового об'єкта за допомогою Decision Tree:", iris.target_names[int(prediction_dt)])

knn_classifier = KNeighborsClassifier()
knn_classifier.fit(X_train, y_train)

y_pred_knn = knn_classifier.predict(X_test)
accuracy_knn = accuracy_score(y_test, y_pred_knn)
print("Точність моделі K-Nearest Neighbors:", accuracy_knn)

conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)
print("Матриця помилок для K-Nearest Neighbors:")
print(conf_matrix_knn)

prediction_knn = knn_classifier.predict(new_object)
print("Класифікація нового об'єкта за допомогою K-Nearest Neighbors:", iris.target_names[int(prediction_knn)])
