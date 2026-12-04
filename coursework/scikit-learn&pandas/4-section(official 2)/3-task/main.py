"""
Курсовий проект, частина 2. Завдання 3 — кластеризація Iris алгоритмом K-Means:
  3а. зі стандартизацією ознак (StandardScaler);
  3б. без стандартизації — висновок щодо необхідності масштабування.
Кроки: дослідження датасету, пропуски, вибір K (правило ліктя + коефіцієнт силуету),
масштабування, кластеризація, оцінка точності, графіки з вірними мітками та з результатами.

Номери кластерів K-Means довільні, тому перед оцінкою точності вони зіставляються
з номерами класів (угорський алгоритм на матриці збігів).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.datasets import load_iris  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import confusion_matrix, silhouette_score, adjusted_rand_score  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
IMG = HERE / "images"
RES = HERE / "results"
IMG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SEED = 42 + 16
COLORS = np.array(["#257de0", "#f47230", "#00b894"])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "figure.dpi": 110})


def kmeans(X, k):
    return KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=SEED).fit(X)


def align(y_true, y_pred):
    """Перейменування кластерів так, щоб вони максимально збігались із класами."""
    cm = confusion_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(-cm)
    mapping = dict(zip(cols, rows))
    return np.array([mapping[c] for c in y_pred])


def choose_k(X, title, path):
    """Правило ліктя (WCSS від K) та коефіцієнт силуету від K."""
    ks = list(range(1, 11))
    wcss = [kmeans(X, k).inertia_ for k in ks]
    sil = [silhouette_score(X, kmeans(X, k).labels_) for k in ks[1:]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    a1.plot(ks, wcss, "o-", color=COLORS[0])
    a1.set_xlabel("K")
    a1.set_ylabel("WCSS (inertia)")
    a1.set_title("Правило ліктя")
    a2.plot(ks[1:], sil, "o-", color=COLORS[1])
    a2.set_xlabel("K")
    a2.set_ylabel("Коефіцієнт силуету")
    a2.set_title("Коефіцієнт силуету")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return ks[1:][int(np.argmax(sil))]


def plot_true_vs_pred(df, y_true, y_al, names, title, path):
    pairs = [(2, 3), (0, 1)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for j, (a, b) in enumerate(pairs):
        for i, (lab, ttl) in enumerate(((y_true, "вірні мітки"), (y_al, "результат кластеризації"))):
            ax = axes[i, j]
            for c in range(3):
                m = lab == c
                ax.scatter(df.iloc[m, a], df.iloc[m, b], s=24, color=COLORS[c], edgecolor="white", lw=0.6,
                           label=names[c])
            if i == 1:
                w = y_al != y_true
                ax.scatter(df.iloc[w, a], df.iloc[w, b], s=70, facecolor="none", edgecolor="#ec4647",
                           lw=1.3, label="помилка")
            ax.set_xlabel(df.columns[a])
            ax.set_ylabel(df.columns[b])
            ax.set_title(ttl, fontsize=10)
            if j == 0:
                ax.legend(fontsize=8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    log = []

    def out(s=""):
        print(s)
        log.append(str(s))

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    out(f"Кількість рядків: {df.shape[0]}, колонок: {df.shape[1]}; ознаки: {list(df.columns)}")
    out(f"Пропусків у даних: {int(df.isnull().sum().sum())}")
    out(f"Розмах ознак, см: {dict((df.max() - df.min()).round(2))}")

    variants = {"зі стандартизацією": ("std", StandardScaler().fit_transform(df)),
                "без стандартизації": ("raw", df.values)}
    rows = []
    for name, (tag, X) in variants.items():
        out(f"\n=== K-Means {name} ===")
        k_sil = choose_k(X, f"Вибір K ({name})", IMG / f"k_choice_{tag}.png")
        K = 3  # «лікоть» на графіку + відома кількість видів ірису
        model = kmeans(X, K)
        y_al = align(iris.target, model.labels_)
        acc = float(np.mean(y_al == iris.target))
        ari = adjusted_rand_score(iris.target, model.labels_)
        sil = silhouette_score(X, model.labels_)
        out(f"K за силуетом = {k_sil}; обрано K = {K}")
        out(f"accuracy = {acc:.3f}; ARI = {ari:.3f}; силует = {sil:.3f}; помилок: {int(np.sum(y_al != iris.target))}")
        rows.append({"дані": name, "K": K, "accuracy": round(acc, 3), "ARI": round(ari, 3),
                     "silhouette": round(sil, 3), "K за силуетом": k_sil})
        plot_true_vs_pred(df, iris.target, y_al, iris.target_names,
                          f"K-Means {name}: accuracy = {acc:.3f}", IMG / f"true_vs_pred_{tag}.png")

    res = pd.DataFrame(rows)
    res.to_csv(RES / "comparison.csv", index=False, encoding="utf-8-sig")
    out("\n" + res.to_string(index=False))
    (RES / "protocol.txt").write_text("\n".join(log), encoding="utf-8")
