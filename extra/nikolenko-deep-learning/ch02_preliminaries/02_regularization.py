"""
Глава 2.2. Функції помилки та регуляризація — приклад книги: 10 зашумлених точок, наближення
многочленами степеня 0…9 методом найменших квадратів. Високий степінь проходить через усі точки,
але коефіцієнти «вибухають» (оверфітинг). Ліки — регуляризатор λ·||w||² (ridge) або λ·||w||₁ (lasso);
L2 рівносильний гаусівському апріорному розподілу на ваги (MAP-оцінка).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all(3)


def true_f(x):
    return -2.2 + 2.0 * x - 3.0 * x ** 2 + 0.5 * x ** 3  # «справжній» многочлен 3-го степеня


def design(x, d):
    return np.vander(x, d + 1, increasing=True)


def ridge(x, y, d, lam):
    X = design(x, d)
    return np.linalg.solve(X.T @ X + lam * np.eye(d + 1), X.T @ y)


def lasso(x, y, d, lam, iters=5000):
    """Координатний спуск для ||y − Xw||²/2 + λ||w||₁ (вільний член не штрафується)."""
    X = design(x, d)
    w = np.zeros(d + 1)
    for _ in range(iters):
        for j in range(d + 1):
            r = y - X @ w + X[:, j] * w[j]
            rho = X[:, j] @ r
            z = X[:, j] @ X[:, j]
            w[j] = rho / z if j == 0 else np.sign(rho) * max(abs(rho) - lam, 0) / z
    return w


if __name__ == "__main__":
    x = np.sort(np.random.uniform(0, 1, 10))
    y = true_f(x) + np.random.normal(0, 0.15, 10)
    xt = np.random.uniform(0, 1, 500)
    yt = true_f(xt) + np.random.normal(0, 0.15, 500)
    grid = np.linspace(0, 1, 400)

    rows, coefs = [], {}
    for d in range(10):
        w = ridge(x, y, d, 0.0) if d < 9 else np.linalg.solve(design(x, 9), y)
        coefs[d] = w
        rows.append({"степінь": d, "RSS train": np.sum((design(x, d) @ w - y) ** 2),
                     "MSE test": np.mean((design(xt, d) @ w - yt) ** 2), "max |w|": np.max(np.abs(w))})
    df = pd.DataFrame(rows)
    T.table(df, "degree_vs_error")
    T.log(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.plot(grid, true_f(grid), color=C.INK, lw=1.2, ls="--", label="справжня функція")
    for d, c in zip((0, 1, 3, 9), (C.GREY, C.AQUA, C.BLUE, C.RED)):
        ax.plot(grid, design(grid, d) @ coefs[d], color=c, label=f"степінь {d}")
    ax.plot(x, y, "o", color=C.INK, ms=6, label="10 точок")
    ax.set_ylim(-3.6, -1.4)
    ax.set_title("Многочлени різних степенів (МНК)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogy(df["степінь"], df["RSS train"] + 1e-12, "o-", color=C.BLUE, label="RSS на навчальних точках")
    ax.semilogy(df["степінь"], df["MSE test"], "s-", color=C.ORANGE, label="MSE на нових точках")
    ax.set_xlabel("степінь многочлена")
    ax.set_title("Оверфітинг: train ↓, test ↑")
    ax.legend(fontsize=8)
    T.save(fig, "overfitting")

    T.log("\nКоефіцієнти многочлена 9-го степеня без регуляризації: " + np.array2string(coefs[9], precision=1))

    # Регуляризація многочлена 9-го степеня
    lams = np.logspace(-8, 1, 60)
    paths = np.array([ridge(x, y, 9, lam) for lam in lams])
    test_mse = [np.mean((design(xt, 9) @ w - yt) ** 2) for w in paths]
    best = lams[int(np.argmin(test_mse))]
    w_r = ridge(x, y, 9, best)
    w_l = lasso(x, y, 9, 0.01)
    T.log(f"Ridge: найкраще λ = {best:.2e}, MSE test = {min(test_mse):.4f}; max|w| = {np.max(np.abs(w_r)):.2f}")
    T.log(f"Lasso (λ=0.01): ненульових коефіцієнтів {int(np.sum(np.abs(w_l) > 1e-6))} з 10 — L1 дає розрідженість")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.plot(grid, true_f(grid), color=C.INK, ls="--", lw=1.2, label="справжня")
    ax.plot(grid, design(grid, 9) @ coefs[9], color=C.RED, label="степінь 9, λ = 0")
    ax.plot(grid, design(grid, 9) @ w_r, color=C.BLUE, label=f"ridge, λ = {best:.1e}")
    ax.plot(grid, design(grid, 9) @ w_l, color=C.AQUA, label="lasso, λ = 0.01")
    ax.plot(x, y, "o", color=C.INK, ms=6)
    ax.set_ylim(-3.6, -1.4)
    ax.set_title("Регуляризований многочлен 9-го степеня")
    ax.legend(fontsize=8)
    ax = axes[1]
    for j in range(10):
        ax.semilogx(lams, paths[:, j], lw=1.2)
    ax.set_xlabel("λ")
    ax.set_title("Шлях коефіцієнтів ridge: λ ↑ — ваги стискаються")
    ax = axes[2]
    ax.loglog(lams, test_mse, color=C.ORANGE)
    ax.axvline(best, color=C.INK2, ls=":")
    ax.set_xlabel("λ")
    ax.set_ylabel("MSE на нових точках")
    ax.set_title("Вибір сили регуляризації")
    T.save(fig, "regularization")
    T.close()
