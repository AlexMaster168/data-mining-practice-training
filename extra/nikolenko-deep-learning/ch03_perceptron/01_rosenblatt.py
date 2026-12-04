"""
Глава 3.2. Як працює перцептрон: правило навчання Розенблатта w ← w + η·(y − ŷ)·x.
  * лінійно роздільні дані: збіжність за скінченну кількість кроків (теорема Новікова: ≤ (R/γ)²);
  * еволюція розділяючої прямої;
  * XOR: одношаровий перцептрон не здатен навчитися (Мінський і Пейперт, 1969).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all(1)


def train_perceptron(X, y, epochs=50, lr=1.0):
    """y ∈ {−1, +1}; повертає ваги, історію ваг і кількість помилок по епохах."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    hist, errs = [w.copy()], []
    for _ in range(epochs):
        e = 0
        for xi, yi in zip(Xb, y):
            if yi * (w @ xi) <= 0:
                w += lr * yi * xi
                e += 1
                hist.append(w.copy())
        errs.append(e)
        if e == 0:
            break
    return w, hist, errs


def line(ax, w, **kw):
    g = np.linspace(-4, 4, 10)
    if abs(w[1]) > 1e-9:
        ax.plot(g, -(w[0] * g + w[2]) / w[1], **kw)


if __name__ == "__main__":
    n = 60
    X = np.vstack([np.random.randn(n, 2) * 0.7 + [1.4, 1.2], np.random.randn(n, 2) * 0.7 + [-1.3, -1.1]])
    y = np.r_[np.ones(n), -np.ones(n)]
    w, hist, errs = train_perceptron(X, y)
    R = np.max(np.linalg.norm(np.hstack([X, np.ones((2 * n, 1))]), axis=1))
    margin = np.min(y * (np.hstack([X, np.ones((2 * n, 1))]) @ w)) / np.linalg.norm(w)
    T.log(f"Роздільні дані: збіжність за {len(errs)} епох, оновлень ваг {len(hist) - 1}; "
          f"межа Новікова (R/γ)² ≈ {(R / margin) ** 2:.0f} оновлень для знайденого відступу γ = {margin:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    ax.scatter(X[:n, 0], X[:n, 1], color=C.BLUE, s=18, label="+1")
    ax.scatter(X[n:, 0], X[n:, 1], color=C.ORANGE, s=18, label="−1")
    for k, hw in enumerate(hist[1::max(1, len(hist) // 6)]):
        line(ax, hw, color=C.GREY, lw=0.8)
    line(ax, w, color=C.INK, lw=2, label="фінальна межа")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_title("Перцептрон Розенблатта: еволюція межі")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(range(1, len(errs) + 1), errs, color=C.BLUE)
    ax.set_xlabel("епоха")
    ax.set_ylabel("помилок за епоху")
    ax.set_title("Збіжність на роздільних даних")

    Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float) * 2 - 1
    yx = np.array([-1, 1, 1, -1])
    wx, _, ex = train_perceptron(Xx, yx, epochs=100)
    T.log(f"XOR: після 100 епох помилок у останній епосі — {ex[-1]} (ніколи не 0: класи лінійно нероздільні)")
    ax = axes[2]
    ax.plot(range(1, len(ex) + 1), ex, color=C.RED)
    ax.set_ylim(0, 4.5)
    ax.set_xlabel("епоха")
    ax.set_ylabel("помилок за епоху")
    ax.set_title("XOR: перцептрон не збігається ніколи")
    T.save(fig, "perceptron")
    T.close()
