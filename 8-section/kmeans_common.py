"""Спільні функції розділу 8: K-Means на датасеті Iris, правило ліктя, силует, графіки."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, confusion_matrix
import dm_library as dm

SEED = 78363 + dm.GN + dm.SN
COLORS = np.array([dm.C_BLUE, dm.C_ORANGE, dm.C_AQUA, dm.C_YELLOW, dm.C_VIOLET])
K_RANGE = range(1, 11)


def kmeans(X, k):
    return KMeans(n_clusters=k, init="k-means++", max_iter=300, n_init=10, random_state=SEED).fit(X)


def elbow_silhouette(X):
    wcss = [kmeans(X, k).inertia_ for k in K_RANGE]
    sil = [np.nan] + [silhouette_score(X, kmeans(X, k).labels_) for k in list(K_RANGE)[1:]]
    return wcss, sil


def elbow_k(wcss):
    """Точка максимальної кривизни: найбільша відстань до хорди між першою і останньою точками."""
    k = np.array(list(K_RANGE), float)
    w = np.asarray(wcss, float)
    p1, p2 = np.array([k[0], w[0]]), np.array([k[-1], w[-1]])
    d = np.abs(np.cross(p2 - p1, np.c_[k, w] - p1)) / np.linalg.norm(p2 - p1)
    return int(k[np.argmax(d)])


def align_labels(y_true, y_pred):
    """Номери кластерів довільні — зіставляємо їх із класами (угорський алгоритм)."""
    cm = confusion_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(-cm)
    mapping = {c: r for r, c in zip(rows, cols)}
    return np.array([mapping.get(c, c) for c in y_pred])


def quality(X, y_true, y_pred):
    y_al = align_labels(y_true, y_pred)
    return {"accuracy": float(np.mean(y_al == y_true)), "ARI": adjusted_rand_score(y_true, y_pred),
            "silhouette": silhouette_score(X, y_pred)}, y_al


def plot_elbow_silhouette(wcss, sil, title, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ks = list(K_RANGE)
    ax1.plot(ks, wcss, "o-", color=dm.C_BLUE)
    ke = elbow_k(wcss)
    ax1.plot(ke, wcss[ke - 1], "o", ms=12, mfc="none", mec=dm.C_RED, mew=2)
    ax1.annotate(f"лікоть: K = {ke}", (ke, wcss[ke - 1]), xytext=(10, 10), textcoords="offset points")
    ax1.set_xlabel("K")
    ax1.set_ylabel("WCSS (inertia)")
    ax1.set_title("Правило ліктя")
    ax2.plot(ks[1:], sil[1:], "o-", color=dm.C_ORANGE)
    ks_best = ks[1:][int(np.nanargmax(sil[1:]))]
    ax2.plot(ks_best, np.nanmax(sil), "o", ms=12, mfc="none", mec=dm.C_RED, mew=2)
    ax2.annotate(f"max: K = {ks_best}", (ks_best, np.nanmax(sil)), xytext=(10, -14), textcoords="offset points")
    ax2.set_xlabel("K")
    ax2.set_ylabel("Коефіцієнт силуету")
    ax2.set_title("Коефіцієнт силуету")
    for ax in (ax1, ax2):
        ax.set_xticks(ks)
    fig.suptitle(title, fontweight="bold")
    dm.save_fig(fig, path)
    return ke, ks_best


def plot_true_vs_pred(df, y_true, y_al, names, title, path):
    pairs = [(2, 3), (0, 1), (0, 2)]
    cols = df.columns
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for j, (a, b) in enumerate(pairs):
        for i, (labels, ttl) in enumerate(((y_true, "вірні мітки"), (y_al, "результат кластеризації"))):
            ax = axes[i, j]
            for c in np.unique(labels):
                m = labels == c
                ax.scatter(df.iloc[m, a], df.iloc[m, b], s=24, color=COLORS[c], edgecolor="white", lw=0.6,
                           label=names[c] if i == 0 else f"кластер → {names[c]}")
            wrong = (y_al != y_true)
            if i == 1 and wrong.any():
                ax.scatter(df.iloc[wrong, a], df.iloc[wrong, b], s=70, facecolor="none", edgecolor=dm.C_RED,
                           lw=1.3, label="помилка")
            ax.set_xlabel(cols[a])
            ax.set_ylabel(cols[b])
            ax.set_title(ttl, fontsize=10)
            if j == 0:
                ax.legend(fontsize=7.5)
    fig.suptitle(title, fontweight="bold")
    dm.save_fig(fig, path)
