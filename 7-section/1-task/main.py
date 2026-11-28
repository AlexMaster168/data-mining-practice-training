"""
Завдання 7.1 — класифікація квітів ірису алгоритмом Decision Tree (п. 7.2, Лістинг 7.1):
дослідження датасету, перевірка пропусків, графіки ознак, розбиття 80/20, навчання,
точність, матриця помилок, дерево рішень, класифікація нового об'єкта.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import dm_library as dm

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
SEED = 78363 + dm.GN + dm.SN
CLASS_COLORS = [dm.C_BLUE, dm.C_ORANGE, dm.C_AQUA]
NEW_OBJECT = [[3.0, 3.7, 4.1, 2.4]]  # новий об'єкт із Лістингу 7.1

if __name__ == "__main__":
    print("------------------\nЗавдання 7.1\n------------------")
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print(f"Рядків: {df.shape[0]}, колонок: {df.shape[1]}")
    print("Ознаки:", iris.feature_names)
    print("Пропусків у даних:", int(df.isnull().sum().sum()))
    print(df["species"].value_counts().to_string())
    dm.save_table(df.describe().T.reset_index(names="ознака"), RES / "describe", floatfmt=".3f")

    g = sns.pairplot(df, hue="species", palette=CLASS_COLORS, corner=True,
                     plot_kws={"s": 22, "edgecolor": "white", "linewidth": 0.6}, height=2.1)
    g.figure.suptitle("Простір ознак датасету Iris", y=1.01, fontweight="bold")
    g.figure.savefig(IMG / "7_1_pairplot.png", bbox_inches="tight")
    plt.close(g.figure)

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=SEED, stratify=iris.target)
    dtc = DecisionTreeClassifier(random_state=SEED)
    dtc.fit(X_train, y_train)
    y_pred = dtc.predict(X_test)
    acc_train, acc = dtc.score(X_train, y_train), dtc.score(X_test, y_test)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Точність: навчальна {acc_train:.3f}, тестова {acc:.3f}")
    print("Матриця помилок:\n", cm)
    report = classification_report(y_test, y_pred, target_names=iris.target_names, digits=3)
    print(report)

    new_cls = iris.target_names[dtc.predict(NEW_OBJECT)[0]]
    print(f"Новий об'єкт {NEW_OBJECT[0]} -> {new_cls}")
    (RES / "protocol_7_1.txt").write_text(
        f"Точність на навчальній вибірці: {acc_train:.3f}\nТочність на тестовій вибірці: {acc:.3f}\n"
        f"Глибина дерева: {dtc.get_depth()}, листків: {dtc.get_n_leaves()}\n"
        f"Новий об'єкт {NEW_OBJECT[0]} -> {new_cls}\n\n{report}\n"
        f"Правила дерева:\n{export_text(dtc, feature_names=iris.feature_names)}", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ConfusionMatrixDisplay(cm, display_labels=iris.target_names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.grid(False)
    ax.set_title(f"Decision Tree: матриця помилок (accuracy = {acc:.3f})")
    ax.set_xlabel("Прогнозований клас")
    ax.set_ylabel("Справжній клас")
    dm.save_fig(fig, IMG / "7_1_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(14, 8))
    plot_tree(dtc, feature_names=iris.feature_names, class_names=list(iris.target_names), filled=True,
              rounded=True, fontsize=8, ax=ax)
    ax.set_title("Дерево рішень навченої моделі")
    dm.save_fig(fig, IMG / "7_1_tree.png")

    imp = pd.Series(dtc.feature_importances_, index=iris.feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(imp.index, imp.values, color=dm.C_BLUE, height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8.5, color=dm.INK)
    ax.set_xlabel("Важливість ознаки")
    ax.set_title("Важливість ознак у дереві рішень")
    ax.grid(axis="y", visible=False)
    dm.save_fig(fig, IMG / "7_1_feature_importance.png")
