"""
Завдання 1.3 (підвищеної складності) — задачу 1.1 вирішити методом середнього (МС)
та порівняти з МНК.

МС: вибірка ділиться на K = 3 частини по N1 = int(N/K) елементів, у кожній
обчислюються середні t_k,mid та y_k,mid (1.16), далі розв'язується система (1.18):
    a0 + a1*t_k,mid + a2*t_k,mid^2 = y_k,mid ,  k = 0, 1, 2
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import solve
import dm_library as dm

GN, SN = dm.GN, dm.SN
IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")


def average_method(t, y, K=3):
    """Метод середнього за формулами (1.16)–(1.18). Повертає коефіцієнти a0..a(K-1)."""
    N1 = len(t) // K
    t_mid = np.array([np.mean(t[k * N1:(k + 1) * N1]) for k in range(K)])
    y_mid = np.array([np.mean(y[k * N1:(k + 1) * N1]) for k in range(K)])
    B = np.vander(t_mid, K, increasing=True)  # [1, t_mid, t_mid^2]  — матричний вигляд (1.12)
    return solve(B, y_mid)


def least_squares_method(t, y, n=2):
    A0, B0 = dm.get_matrix_LSM(t, y, n)
    return solve(A0, B0)


if __name__ == "__main__":
    print("------------------\nЗавдання 1.3\n------------------")
    a = np.array([10 + 2 * GN, 0.01 + 0.002 * SN, 0.005 + 0.0001 * SN])
    t = np.arange(1.0, 101.0, 1.0)
    N = len(t)
    y = dm.get_polinom(a, t)
    noise_levels = [0.1, 0.25, 0.5, 1.0]

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, noise_level in zip(axes.ravel(), noise_levels):
        sigma = np.max(np.abs(y)) * noise_level / 3
        np.random.seed(7319014)
        y_exp = y + np.random.normal(0, sigma, size=N)

        for name, a_est in (("МНК", least_squares_method(t, y_exp)),
                            ("МС", average_method(t, y_exp))):
            st = dm.deviation_stats(y, dm.get_polinom(a_est, t))
            d_a = np.abs((a - a_est) / a)
            rows.append({"noise_level": noise_level, "метод": name,
                         "a0*": a_est[0], "a1*": a_est[1], "a2*": a_est[2],
                         "δa0": d_a[0], "δa1": d_a[1], "δa2": d_a[2], "σ[Δy]": st["std"]})
            print(f"noise={noise_level:<5} {name}: a*={np.array2string(a_est, precision=5)}, "
                  f"δa={np.array2string(d_a, precision=3)}, σ[Δy]={st['std']:.4e}")

        a_lsm = least_squares_method(t, y_exp)
        a_avg = average_method(t, y_exp)
        ax.plot(t, y_exp, color=dm.C_NOISE, lw=1, marker="o", ms=2.5, label="Зашумлені дані")
        ax.plot(t, y, color=dm.C_BLUE, label="Ідеальна модель")
        ax.plot(t, dm.get_polinom(a_lsm, t), color=dm.C_ORANGE, ls="--", label="МНК")
        ax.plot(t, dm.get_polinom(a_avg, t), color=dm.C_VIOLET, ls=":", lw=2.4,
                label="Метод середнього")
        ax.set_title(f"noise_level = {noise_level}")
        ax.set_ylabel("y(t)")
    for ax in axes[1]:
        ax.set_xlabel("t")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Завдання 1.3 — МНК проти методу середнього", fontweight="bold")
    dm.save_fig(fig, IMG / "1_3_lsm_vs_average.png")

    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_1_3")

    # Порівняння СКВ відхилення двох методів
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.38
    x = np.arange(len(noise_levels))
    for i, (name, c) in enumerate((("МНК", dm.C_ORANGE), ("МС", dm.C_VIOLET))):
        vals = df[df["метод"] == name]["σ[Δy]"].values
        ax.bar(x + (i - 0.5) * w, vals, width=w - 0.03, color=c, label=name)
    ax.set_xticks(x, [str(v) for v in noise_levels])
    ax.set_xlabel("noise_level")
    ax.set_ylabel("СКВ відхилення від ідеальної моделі")
    ax.set_title("Точність МНК і методу середнього")
    ax.legend()
    ax.grid(axis="x", visible=False)
    dm.save_fig(fig, IMG / "1_3_std_compare.png")
    print("\n", df.to_string(index=False))
