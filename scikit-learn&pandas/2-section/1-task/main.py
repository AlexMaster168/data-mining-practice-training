import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

print(f'Кількість рядків та колонок: {df.shape}')
print(f'Назви ознак: {df.columns}')

print(f'Кількість прогалин у даних: {df.isna().sum().sum()}')

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)

dtc = DecisionTreeClassifier(random_state=5)
dtc.fit(X_train, y_train)

accuracy = dtc.score(X_test, y_test)
print(f'Точність моделі: {accuracy:.2f}')

y_pred = dtc.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print('Матриця помилок:')
print(cm)

plt.figure(figsize=(20, 10))
plot_tree(dtc, filled=True, feature_names=iris.feature_names, class_names=iris.target_names, rounded=True)
plt.show()

new_data = [[5.1, 3.5, 1.4, 0.2]]
prediction = dtc.predict(new_data)
print(f'Класифікація нового об\'єкта: {iris.target_names[prediction[0]]}')
