"""
Глава 10.2. Алгоритм EM на прикладі суміші гаусіан — з нуля на NumPy.
E-крок: відповідальності γ_ik = π_k N(x_i | μ_k, Σ_k) / Σ_j π_j N(x_i | μ_j, Σ_j).
M-крок: π_k, μ_k, Σ_k — зважені оцінки максимальної правдоподібності.
  * знімки кластеризації на різних ітераціях;
  * монотонне зростання логарифма правдоподібності (властивість EM);
  * порівняння з sklearn.mixture.GaussianMixture і вибір кількості компонент за BIC.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from scipy.stats import multivariate_normal  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all(4)


def em(X, K, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    mu = X[rng.choice(n, K, replace=False)]
    S = np.array([np.cov(X.T) for _ in range(K)])
    pi = np.full(K, 1 / K)
    hist, ll = [], []
    for it in range(iters):
        dens = np.column_stack([pi[k] * multivariate_normal.pdf(X, mu[k], S[k]) for k in range(K)])
        ll.append(np.log(dens.sum(1)).sum())
        g = dens / dens.sum(1, keepdims=True)                     # E-крок
        Nk = g.sum(0)                                             # M-крок
        pi = Nk / n
        mu = (g.T @ X) / Nk[:, None]
        S = np.array([((g[:, k, None] * (X - mu[k])).T @ (X - mu[k])) / Nk[k] + 1e-6 * np.eye(d) for k in range(K)])
        hist.append((mu.copy(), S.copy(), g.argmax(1)))
    return pi, mu, S, np.array(ll), hist


def ellipse(ax, m, S, c):
    w, v = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    for k in (1, 2):
        ax.add_patch(Ellipse(m, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fc="none", ec=c, lw=1.5,
                             alpha=1 if k == 1 else 0.5))


if __name__ == "__main__":
    true = [([0, 0], [[1, 0.6], [0.6, 1]]), ([4, 3], [[0.6, -0.3], [-0.3, 0.8]]), ([-3, 4], [[1.2, 0], [0, 0.3]])]
    X = np.vstack([np.random.multivariate_normal(m, S, n) for (m, S), n in zip(true, (250, 200, 150))])
    pi, mu, S, ll, hist = em(X, 3)
    T.log(f"EM: logL {ll[0]:.1f} → {ll[-1]:.1f}; монотонно не спадає: {bool(np.all(np.diff(ll) >= -1e-6))}")
    T.log("Оцінені ваги: " + np.array2string(pi, precision=3) + "; центри:\n" + np.array2string(mu, precision=2))
    sk = GaussianMixture(3, random_state=0).fit(X)
    T.log(f"sklearn GaussianMixture: середній logL на точку {sk.score(X):.4f}, наш EM {ll[-1] / len(X):.4f}")

    shots = [0, 2, 8, len(hist) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, it in zip(axes, shots):
        m, Sk, lab = hist[it]
        ax.scatter(X[:, 0], X[:, 1], c=[C.PALETTE[k] for k in lab], s=6, alpha=0.6)
        for k in range(3):
            ellipse(ax, m[k], Sk[k], C.INK)
        ax.set_title(f"ітерація {it + 1}")
        ax.set_aspect("equal")
    fig.suptitle("EM для суміші трьох гаусіан", fontweight="bold")
    T.save(fig, "iterations")

    rows = []
    for K in range(1, 8):
        g = GaussianMixture(K, random_state=0, n_init=3).fit(X)
        rows.append({"K": K, "BIC": g.bic(X), "logL на точку": g.score(X)})
    df = pd.DataFrame(rows)
    T.table(df, "bic", ".2f")
    T.log(f"Найкраще K за BIC: {int(df.K[df.BIC.idxmin()])}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    a1.plot(range(1, len(ll) + 1), ll, "o-", ms=3, color=C.BLUE)
    a1.set_xlabel("ітерація")
    a1.set_ylabel("log L")
    a1.set_title("Логарифм правдоподібності монотонно зростає")
    a2.plot(df.K, df.BIC, "o-", color=C.ORANGE)
    a2.set_xlabel("кількість компонент K")
    a2.set_ylabel("BIC (менше — краще)")
    a2.set_title("Вибір K за BIC")
    T.save(fig, "loglik_bic")
    T.close()
