"""
Глава 2.4. Градієнтний спуск — основи.
  * вплив швидкості навчання η на квадратичній функції f(w) = ½ wᵀAw: повільно / оптимально / розбіжність;
  * число обумовленості κ = λmax/λmin: «зигзаг» в ярах; теоретичні межі η < 2/λmax, швидкість (κ−1)/(κ+1);
  * стохастичний градієнтний спуск на лінійній регресії: шум оцінки градієнта та розмір міні-батчу.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()


def gd(A, w0, lr, steps=60):
    w = np.array(w0, float)
    path = [w.copy()]
    for _ in range(steps):
        w = w - lr * A @ w
        path.append(w.copy())
    return np.array(path)


def contour(ax, A, lim=3.2):
    g = np.linspace(-lim, lim, 200)
    X, Y = np.meshgrid(g, g)
    Z = 0.5 * (A[0, 0] * X ** 2 + 2 * A[0, 1] * X * Y + A[1, 1] * Y ** 2)
    ax.contour(X, Y, Z, levels=np.geomspace(0.01, Z.max(), 14), colors=C.GREY, linewidths=0.7)
    ax.set_aspect("equal")


if __name__ == "__main__":
    A = np.diag([1.0, 10.0])  # κ = 10
    lmax = 10.0
    w0 = [-3.0, 1.0]
    cases = [(0.02, "η = 0.02 — повільно"), (2 / (1 + lmax), "η = 2/(λmin+λmax) — оптимум"),
             (0.19, "η = 0.19 — зигзаг"), (0.205, "η = 0.205 > 2/λmax — розбіжність")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    rows = []
    for ax, (lr, title) in zip(axes, cases):
        contour(ax, A)
        path = gd(A, w0, lr, 40)
        ax.plot(path[:, 0], path[:, 1], "o-", ms=2.5, lw=1, color=C.ORANGE)
        ax.plot(0, 0, "*", color=C.INK, ms=10)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_title(title, fontsize=9.5)
        f = 0.5 * np.einsum("ij,jk,ik->i", path, A, path)
        rows.append({"η": lr, "f після 40 кроків": f[-1]})
    T.save(fig, "learning_rates")
    T.table(pd.DataFrame(rows), "learning_rates")

    # Число обумовленості
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rows = []
    for kappa, c in zip((1, 4, 16, 64, 256), C.PALETTE):
        A = np.diag([1.0, kappa])
        lr = 2 / (1 + kappa)
        path = gd(A, [1.0, 1.0], lr, 200)
        f = 0.5 * np.einsum("ij,jk,ik->i", path, A, path)
        ax.semilogy(f + 1e-30, color=c, label=f"κ = {kappa}")
        rows.append({"κ": kappa, "теор. множник (κ−1)/(κ+1)": (kappa - 1) / (kappa + 1),
                     "кроків до f < 1e-6": int(np.argmax(f < 1e-6)) if (f < 1e-6).any() else ">200"})
    ax.set_ylim(1e-12, 1e3)
    ax.set_xlabel("ітерація")
    ax.set_ylabel("f(w)")
    ax.set_title("Збіжність GD з оптимальним η залежно від обумовленості")
    ax.legend()
    T.save(fig, "condition_number")
    df = pd.DataFrame(rows)
    T.table(df, "condition_number")
    T.log(df.to_string(index=False))

    # SGD на лінійній регресії: розмір міні-батчу
    n, d = 2000, 10
    X = np.random.randn(n, d)
    w_true = np.random.randn(d)
    y = X @ w_true + 0.5 * np.random.randn(n)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for bs, c in zip((1, 8, 64, n), C.PALETTE):
        w = np.zeros(d)
        losses = []
        lr = 0.01 if bs == 1 else 0.05
        for epoch_step in range(3000):
            idx = np.random.randint(0, n, bs)
            grad = X[idx].T @ (X[idx] @ w - y[idx]) / bs
            w -= lr * grad
            if epoch_step % 10 == 0:
                losses.append(np.mean((X @ w - y) ** 2))
        ax.semilogy(np.arange(len(losses)) * 10, losses, color=c, label=f"батч {bs}" + (" (повний GD)" if bs == n else ""))
    ax.axhline(0.25, color=C.INK2, ls=":", label="дисперсія шуму 0.25")
    ax.set_xlabel("крок оновлення")
    ax.set_ylabel("MSE на всій вибірці")
    ax.set_title("Стохастичний градієнтний спуск: шум і розмір міні-батчу")
    ax.legend(fontsize=8)
    T.save(fig, "sgd_batch")
    T.close()
