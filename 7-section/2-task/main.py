"""
Завдання 7.2 — варіант SN = 16 парний, тому основний класифікатор — K-Nearest Neighbors
(п. 7.3) з підбором оптимального K за графіком «точність від K». Для додаткових балів
також застосовано Gaussian Naive Bayes (п. 7.4) і результати порівняно.

ВИПРАВЛЕНО: у попередній версії для парного варіанту використовувався лише GaussianNB.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import dm_library as dm

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
SEED = 78363 + dm.GN + dm.SN
NEW_OBJECT = [[3.0, 3.7, 4.1, 2.4]]
K_RANGE = range(1, 31)

if __name__ == "__main__":
    print("------------------\nЗавдання 7.2\n------------------")
    print(f"Варіант SN = {dm.SN} — {'парний -> KNN' if dm.SN % 2 == 0 else 'непарний -> GaussianNB'}")
    iris = load_iris()
    print(f"Рядків: {iris.data.shape[0]}, ознак: {iris.data.shape[1]} — {iris.feature_names}")
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=SEED, stratify=iris.target)

    # Підбір K: точність на тестовій вибірці та 5-кратна крос-валідація на навчальній
    # (на 30 тестових об'єктах точність дуже «зерниста», тому K обирається за CV)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    test_acc, cv_acc = [], []
    for k in K_RANGE:
        knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        test_acc.append(knn.score(X_test, y_test))
        cv_acc.append(cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=cv).mean())
    k_opt = int(list(K_RANGE)[int(np.argmax(cv_acc))])
    print(f"Оптимальне K (за CV) = {k_opt}")
    dm.save_table(pd.DataFrame({"K": list(K_RANGE), "точність (тест)": test_acc, "точність (CV)": cv_acc}),
                  RES / "knn_accuracy_vs_k", floatfmt=".3f")

    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(list(K_RANGE), test_acc, "o-", color=dm.C_BLUE, ms=4, label="Тестова вибірка (30 об'єктів)")
    ax.plot(list(K_RANGE), cv_acc, "s--", color=dm.C_ORANGE, ms=4, label="5-кратна крос-валідація")
    ax.axvline(k_opt, color=dm.INK_2, ls=":", lw=1.2)
    ax.annotate(f"K* = {k_opt}", (k_opt, max(cv_acc)), xytext=(6, 8), textcoords="offset points", fontsize=9)
    ax.set_xlabel("K — кількість найближчих сусідів")
    ax.set_ylabel("Точність")
    ax.set_title("KNN: залежність точності від K")
    ax.legend(loc="lower left")
    dm.save_fig(fig, IMG / "7_2_knn_accuracy_vs_k.png")

    models = {f"KNN (K = {k_opt})": KNeighborsClassifier(n_neighbors=k_opt), "Gaussian NB": GaussianNB()}
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = model.score(X_test, y_test)
        new_cls = iris.target_names[model.predict(NEW_OBJECT)[0]]
        cv_m = cross_val_score(model, iris.data, iris.target, cv=StratifiedKFold(10, shuffle=True,
                                                                                 random_state=SEED)).mean()
        rows.append({"модель": name, "точність (тест)": acc, "точність (10-fold CV)": cv_m,
                     "новий об'єкт": new_cls})
        print(f"{name}: тест {acc:.3f}, CV {cv_m:.3f}, новий об'єкт -> {new_cls}")
        print(confusion_matrix(y_test, y_pred))
        ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=iris.target_names).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.grid(False)
        ax.set_title(f"{name}: accuracy = {acc:.3f}")
        ax.set_xlabel("Прогнозований клас")
        ax.set_ylabel("Справжній клас")
    dm.save_fig(fig, IMG / "7_2_confusion_matrices.png")
    dm.save_table(pd.DataFrame(rows), RES / "table_7_2", floatfmt=".3f")
