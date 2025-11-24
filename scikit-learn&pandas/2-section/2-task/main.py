import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import os

if not os.path.exists('images'):
    os.makedirs('images')

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)

X_train_df = pd.DataFrame(X_train, columns=iris.feature_names)
X_test_df = pd.DataFrame(X_test, columns=iris.feature_names)

gnb = GaussianNB()
gnb.fit(X_train_df, y_train)

y_pred_gnb = gnb.predict(X_test_df)
accuracy_gnb = accuracy_score(y_test, y_pred_gnb)

cm_gnb = confusion_matrix(y_test, y_pred_gnb)

dtc = DecisionTreeClassifier(random_state=5)
dtc.fit(X_train_df, y_train)

y_pred_dtc = dtc.predict(X_test_df)
accuracy_dtc = accuracy_score(y_test, y_pred_dtc)

cm_dtc = confusion_matrix(y_test, y_pred_dtc)

plt.figure(figsize=(10, 5))
plt.bar(['Гауссовский NB', 'Дерево решений'], [accuracy_gnb, accuracy_dtc], color=['blue', 'green'])
plt.title('Точность классификаторов')
plt.ylabel('Точность')
plt.savefig('images/точность_классификаторов.png')
plt.show()
plt.close()

plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
plt.title('Матрица ошибок для Гауссовского NB')
plt.imshow(cm_gnb, cmap='Blues', interpolation='nearest')
plt.colorbar()
plt.xticks(ticks=[0, 1, 2], labels=iris.target_names)
plt.yticks(ticks=[0, 1, 2], labels=iris.target_names)

plt.subplot(1, 2, 2)
plt.title('Матрица ошибок для Дерева решений')
plt.imshow(cm_dtc, cmap='Greens', interpolation='nearest')
plt.colorbar()
plt.xticks(ticks=[0, 1, 2], labels=iris.target_names)
plt.yticks(ticks=[0, 1, 2], labels=iris.target_names)

plt.tight_layout()
plt.savefig('images/матрицы_ошибок.png')
plt.show()
plt.close()

new_data = [[5.1, 3.5, 1.4, 0.2]]

new_data_df = pd.DataFrame(new_data, columns=iris.feature_names)

prediction_gnb = gnb.predict(new_data_df)
prediction_dtc = dtc.predict(new_data_df)

print(f'Точность классификатора Гауссовский Naive Bayes: {accuracy_gnb:.2f}')
print(f'Точность классификатора Дерево решений: {accuracy_dtc:.2f}')

print(f'Классификация классификатора Гауссовский Naive Bayes: {iris.target_names[prediction_gnb[0]]}')
print(f'Классификация классификатора Дерево решений: {iris.target_names[prediction_dtc[0]]}')
