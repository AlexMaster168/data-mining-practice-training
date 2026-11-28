"""
Курсовий проект, частина 2. Завдання 2 — класифікація квітів ірису.

Розв'язано обидва варіанти:
  2а. Decision Tree Classifier — для всіх варіантів;
  2б. K-Nearest Neighbors Classifier — парний варіант (мій, 16);
  2в. Gaussian Naive Bayes Classifier — непарний варіант.
Кроки: дослідження датасету, перевірка пропусків, графіки ознак, розбиття 80/20,
навчання, точність, матриця помилок, дерево рішень, класифікація нового об'єкта.

Результати: images/ (графіки) та results/ (протокол).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # графіки зберігаються у файли
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.datasets import load_iris  # noqa: E402
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
IMG = HERE / "images"
RES = HERE / "results"
IMG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SN = 16                          # номер у списку групи (варіант)
SEED = 42 + SN                   # фіксований seed — результати відтворювані
NEW_OBJECT = [[5.9, 3.0, 5.1, 1.8]]  # новий об'єкт для класифікації (см)
COLORS = ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "figure.dpi": 110})

if __name__ == "__main__":
    log = []

    def out(s=""):
        print(s)
        log.append(str(s))

    # 1. Дослідження датасету
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    out(f"Кількість рядків: {df.shape[0]}, колонок: {df.shape[1]} (4 ознаки + клас)")
    out(f"Назви ознак: {iris.feature_names}")
    out(f"Класи: {list(iris.target_names)}, по {np.bincount(iris.target)[0]} об'єктів")

    # 2. Перевірка пропусків
    out(f"Пропусків у даних: {int(df.isnull().sum().sum())}")

    # 3. Графіки ознак (попарні діаграми розсіювання та розподіли)
    g = sns.pairplot(df, hue="species", palette=COLORS, corner=True, height=2.1,
                     plot_kws={"s": 22, "edgecolor": "white", "linewidth": 0.6})
    g.figure.suptitle("Простір ознак датасету Iris", y=1.01, fontweight="bold")
    g.figure.savefig(IMG / "pairplot.png", bbox_inches="tight")
    plt.close(g.figure)

    # 4. Розбиття 80/20 (stratify — однакова частка класів у вибірках)
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=SEED, stratify=iris.target)
    out(f"Навчальна вибірка: {len(X_train)}, тестова: {len(X_test)}")

    # ---------------- 2а. Decision Tree ----------------
    out("\n=== Decision Tree Classifier ===")
    dtc = DecisionTreeClassifier(random_state=SEED).fit(X_train, y_train)   # 5. навчання
    acc_dt = dtc.score(X_test, y_test)                                     # 6. точність
    cm_dt = confusion_matrix(y_test, dtc.predict(X_test))                  # 7. матриця помилок
    out(f"Точність на тестовій вибірці: {acc_dt:.3f}")
    out(f"Матриця помилок:\n{cm_dt}")
    fig, ax = plt.subplots(figsize=(14, 8))                                # 8. дерево рішень
    plot_tree(dtc, feature_names=iris.feature_names, class_names=list(iris.target_names),
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title("Дерево рішень навченої моделі")
    fig.savefig(IMG / "decision_tree.png", bbox_inches="tight")
    plt.close(fig)
    out(f"Новий об'єкт {NEW_OBJECT[0]} -> {iris.target_names[dtc.predict(NEW_OBJECT)[0]]}")  # 9.

    # ---------------- 2б. KNN (парний варіант) ----------------
    out("\n=== K-Nearest Neighbors Classifier (парний варіант) ===")
    # Підбір K за 5-кратною крос-валідацією на навчальній вибірці
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    ks = list(range(1, 31))
    cv_acc = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=cv).mean() for k in ks]
    k_opt = ks[int(np.argmax(cv_acc))]
    knn = KNeighborsClassifier(n_neighbors=k_opt).fit(X_train, y_train)
    acc_knn = knn.score(X_test, y_test)
    cm_knn = confusion_matrix(y_test, knn.predict(X_test))
    out(f"Оптимальне K = {k_opt}; точність на тестовій вибірці: {acc_knn:.3f}")
    out(f"Матриця помилок:\n{cm_knn}")
    out(f"Новий об'єкт {NEW_OBJECT[0]} -> {iris.target_names[knn.predict(NEW_OBJECT)[0]]}")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(ks, cv_acc, "o-", color=COLORS[0], ms=4)
    ax.axvline(k_opt, color="#666666", ls=":")
    ax.set_xlabel("K")
    ax.set_ylabel("Точність (5-fold CV)")
    ax.set_title(f"KNN: точність від K, K* = {k_opt}")
    fig.savefig(IMG / "knn_accuracy_vs_k.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- 2в. Gaussian Naive Bayes (непарний варіант) ----------------
    out("\n=== Gaussian Naive Bayes Classifier (непарний варіант) ===")
    gnb = GaussianNB().fit(X_train, y_train)   # параметрів для підбору немає
    acc_gnb = gnb.score(X_test, y_test)
    cm_gnb = confusion_matrix(y_test, gnb.predict(X_test))
    out(f"Точність на тестовій вибірці: {acc_gnb:.3f}")
    out(f"Матриця помилок:\n{cm_gnb}")
    out(f"Новий об'єкт {NEW_OBJECT[0]} -> {iris.target_names[gnb.predict(NEW_OBJECT)[0]]}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, cm, name, acc in ((axes[0], cm_dt, "Decision Tree", acc_dt), (axes[1], cm_knn, f"KNN, K={k_opt}", acc_knn),
                              (axes[2], cm_gnb, "Gaussian NB", acc_gnb)):
        ConfusionMatrixDisplay(cm, display_labels=iris.target_names).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.grid(False)
        ax.set_title(f"{name}: accuracy = {acc:.3f}")
        ax.set_xlabel("Прогнозований клас")
        ax.set_ylabel("Справжній клас")
    fig.tight_layout()
    fig.savefig(IMG / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    (RES / "protocol.txt").write_text("\n".join(log), encoding="utf-8")
