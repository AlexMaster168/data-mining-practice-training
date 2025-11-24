from sklearn.datasets import load_iris

iris = load_iris()
print("Кількість рядків та колонок:", iris.data.shape)
print("Назви ознак:", iris.feature_names)

import numpy as np

print("Чи є пропущені значення у даних:", np.isnan(iris.data).any())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

from sklearn.tree import DecisionTreeClassifier

decision_tree_classifier = DecisionTreeClassifier(random_state=42)
decision_tree_classifier.fit(X_train, y_train)

from sklearn.metrics import accuracy_score

y_pred = decision_tree_classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Точність моделі Decision Tree:", accuracy)

from sklearn.metrics import confusion_matrix

conf_matrix = confusion_matrix(y_test, y_pred)
print("Матриця помилок:")
print(conf_matrix)

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(15, 10))
plot_tree(decision_tree_classifier, feature_names=iris.feature_names, class_names=iris.target_names, filled=True)
plt.show()

import seaborn as sns

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='g', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel('Прогнозованний')
plt.ylabel('Текущий')
plt.title('Матриця Помилок')
plt.show()

new_object = [[5.1, 3.5, 1.4, 0.2]]
predicted_class = decision_tree_classifier.predict(new_object)
print("Класифікований клас для нового об'єкта:", iris.target_names[predicted_class][0])



