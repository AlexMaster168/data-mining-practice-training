"""
Глава 3.5. Глибокі мережі: багатошаровий перцептрон і алгоритм зворотного поширення помилки — з нуля на NumPy.
  * XOR, «два місяці», «концентричні кола»: межі рішень залежно від кількості прихованих нейронів;
  * перевірка аналітичного градієнта (backprop) скінченними різницями;
  * XOR з 2 прихованими нейронами: розв'язний, але має локальні мінімуми — частка успішних запусків з 50 ініціалізацій.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.datasets import make_moons, make_circles  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()


class MLP:
    """Повнозв'язна мережа: tanh у прихованих шарах, sigmoid на виході, бінарна перехресна ентропія."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X):
        self.h = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.h[-1] @ W + b
            self.h.append(np.tanh(z) if i < len(self.W) - 1 else 1 / (1 + np.exp(-z)))
        return self.h[-1].ravel()

    def loss(self, X, y):
        p = np.clip(self.forward(X), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def backward(self, y):
        """Зворотне поширення: δ_L = p − y (для σ + перехресної ентропії), δ_l = (δ_{l+1} Wᵀ) ⊙ (1 − h²)."""
        n = len(y)
        delta = (self.h[-1].ravel() - y)[:, None] / n
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, self.h[i].T @ delta)
            gb.insert(0, delta.sum(0))
            if i:
                delta = (delta @ self.W[i].T) * (1 - self.h[i] ** 2)
        return gW, gb

    def fit(self, X, y, lr=0.5, epochs=3000):
        hist = []
        for _ in range(epochs):
            self.forward(X)
            gW, gb = self.backward(y)
            for i in range(len(self.W)):
                self.W[i] -= lr * gW[i]
                self.b[i] -= lr * gb[i]
            hist.append(self.loss(X, y))
        return hist


def gradcheck():
    X = np.random.randn(16, 2)
    y = (np.random.rand(16) > 0.5).astype(float)
    m = MLP([2, 5, 4, 1], seed=1)
    m.forward(X)
    gW, _ = m.backward(y)
    eps, errs = 1e-6, []
    for li in range(len(m.W)):
        r, c = m.W[li].shape
        for idx in [(0, 0), (r - 1, c - 1), (r // 2, c // 2)]:
            old = m.W[li][idx]
            m.W[li][idx] = old + eps
            lp = m.loss(X, y)
            m.W[li][idx] = old - eps
            lm = m.loss(X, y)
            m.W[li][idx] = old
            num = (lp - lm) / (2 * eps)
            errs.append({"шар": li, "вага": str(idx), "backprop": gW[li][idx], "числово": num,
                         "відн. похибка": abs(gW[li][idx] - num) / max(1e-12, abs(num) + abs(gW[li][idx]))})
    return pd.DataFrame(errs)


def boundary(ax, m, X, y, title):
    g = np.linspace(X.min() - 0.5, X.max() + 0.5, 250)
    GX, GY = np.meshgrid(g, g)
    P = m.forward(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
    ax.contourf(GX, GY, P, levels=[0, 0.5, 1], colors=["#fde3d4", "#d8e8fb"], alpha=0.9)
    ax.contour(GX, GY, P, levels=[0.5], colors=C.INK, linewidths=1)
    ax.scatter(X[:, 0], X[:, 1], c=[C.BLUE if t else C.ORANGE for t in y], s=10)
    acc = np.mean((m.forward(X) > 0.5) == y)
    ax.set_title(f"{title}\nточність {acc:.2f}", fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    return acc


if __name__ == "__main__":
    df = gradcheck()
    T.table(df, "gradcheck", ".3e")
    T.log("Перевірка градієнта backprop:\n" + df.to_string(index=False))

    Xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    yor = np.array([0, 1, 1, 0], float)
    data = {"XOR": (np.repeat(Xor, 25, 0) + np.random.randn(100, 2) * 0.08, np.repeat(yor, 25)),
            "два місяці": make_moons(300, noise=0.15, random_state=0),
            "кола": make_circles(300, noise=0.08, factor=0.45, random_state=0)}
    hidden = [0, 2, 4, 16]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    rows = []
    for r, (name, (X, y)) in enumerate(data.items()):
        X = (X - X.mean(0)) / X.std(0)
        for c, h in enumerate(hidden):
            m = MLP([2, 1] if h == 0 else [2, h, 1], seed=0)
            hist = m.fit(X, y, lr=0.5, epochs=4000)
            acc = boundary(axes[r, c], m, X, y, f"{name}: " + ("без прихованого шару" if h == 0 else f"{h} прихованих"))
            rows.append({"дані": name, "прихованих нейронів": h, "точність": acc, "фінальна втрата": hist[-1]})
    T.save(fig, "decision_boundaries")
    df = pd.DataFrame(rows)
    T.table(df, "accuracy", ".3f")
    T.log(df.to_string(index=False))

    # XOR: скільки випадкових ініціалізацій приводять до розв'язку
    X, y = data["XOR"]
    X = (X - X.mean(0)) / X.std(0)
    restarts, runs = [], {}
    for h in (2, 3, 4):
        for seed in range(50):
            m = MLP([2, h, 1], seed=seed)
            hist = m.fit(X, y, lr=0.5, epochs=4000)
            acc = np.mean((m.forward(X) > 0.5) == y)
            restarts.append({"прихованих нейронів": h, "seed": seed, "точність": acc, "фінальна втрата": hist[-1]})
            runs.setdefault((h, acc == 1.0), (m, hist))
    rs = pd.DataFrame(restarts)
    summ = rs.groupby("прихованих нейронів").agg(
        **{"частка розв'язаних (точність 100%)": ("точність", lambda a: np.mean(a == 1.0)),
           "медіанна фінальна втрата": ("фінальна втрата", "median")}).reset_index()
    T.table(summ, "xor_restarts", ".3f")
    T.log("XOR, 50 ініціалізацій:" + chr(10) + summ.to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].bar(summ["прихованих нейронів"].astype(str), summ["частка розв'язаних (точність 100%)"], color=C.BLUE)
    axes[0].set_xlabel("прихованих нейронів")
    axes[0].set_ylabel("частка розв'язаних запусків")
    axes[0].set_title("XOR: 50 випадкових ініціалізацій")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="x", visible=False)
    for ax, ok in zip(axes[1:], (True, False)):
        if (2, ok) in runs:
            boundary(ax, runs[(2, ok)][0], X, y, "2 прихованих: " + ("розв'язок" if ok else "локальний мінімум"))
    T.save(fig, "xor_restarts")
    T.close()
