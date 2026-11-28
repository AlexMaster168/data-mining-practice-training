"""
Завдання 1.1 — параметрична ідентифікація полінома 2-го ступеня (1.10) методом найменших квадратів.

Ідеальна модель: y(t) = a0 + a1*t + a2*t^2, t = 1..100 з кроком 1
    a0 = 10 + 2*GN,  a1 = 0.01 + 0.002*SN,  a2 = 0.005 + 0.0001*SN
Шум: центрований нормальний, sigma = y_max * noise_level / 3 (1.16)
Рівні шуму: 0.1, 0.25, 0.5, 1.0
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm

GN, SN = dm.GN, dm.SN
IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")

if __name__ == "__main__":
    print("------------------\nЗавдання 1.1\n------------------")
    a = np.array([10 + 2 * GN, 0.01 + 0.002 * SN, 0.005 + 0.0001 * SN])
    print(f"Варіант GN={GN}, SN={SN}. Коефіцієнти ідеальної моделі: {a}")

    t = np.arange(1.0, 101.0, 1.0)
    N = len(t)
    y = dm.get_polinom(a, t)
    noise_levels = [0.1, 0.25, 0.5, 1.0]

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, noise_level in zip(axes.ravel(), noise_levels):
        y_max = np.max(np.abs(y))
        sigma = y_max * noise_level / 3
        np.random.seed(7319014)
        y_exp = y + np.random.normal(0, sigma, size=N)

        a_appr = np.polyfit(t, y_exp, len(a) - 1)[::-1]     # індекс = ступінь
        d_a = np.abs((a - a_appr) / a)
        y_appr = dm.get_polinom(a_appr, t)
        st = dm.deviation_stats(y, y_appr)

        print(f"\nnoise_level = {noise_level}, y_max = {y_max:.4f}, sigma = {sigma:.4f}")
        print("МНК-оцінки:", np.array2string(a_appr, precision=6))
        print("Відносні похибки коефіцієнтів:", np.array2string(d_a, precision=4))
        print(f"Відхилення: середнє={st['mean']:.4e}, max={st['max_abs']:.4e}, "
              f"D={st['var']:.4e}, СКВ={st['std']:.4e}")

        rows.append({
            "noise_level": noise_level, "sigma": sigma,
            "a0*": a_appr[0], "a1*": a_appr[1], "a2*": a_appr[2],
            "δa0": d_a[0], "δa1": d_a[1], "δa2": d_a[2],
            "M[Δy]": st["mean"], "max|Δy|": st["max_abs"], "σ[Δy]": st["std"],
        })

        ax.plot(t, y_exp, color=dm.C_NOISE, lw=1, marker="o", ms=2.5, label="Зашумлені дані")
        ax.plot(t, y, color=dm.C_BLUE, label="Ідеальна модель")
        ax.plot(t, y_appr, color=dm.C_ORANGE, ls="--", label="Ідентифікована модель (МНК)")
        ax.set_title(f"noise_level = {noise_level}  (σ = {sigma:.2f})")
        ax.set_ylabel("y(t)")
    for ax in axes[1]:
        ax.set_xlabel("t")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Завдання 1.1 — МНК-ідентифікація полінома 2-го ступеня", fontweight="bold")
    dm.save_fig(fig, IMG / "1_1_mnk_poly2.png")

    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_1_1")
    print("\n", df.to_string(index=False))

    # Окремий графік: як ростуть похибки коефіцієнтів із рівнем шуму
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, c in enumerate([dm.C_BLUE, dm.C_ORANGE, dm.C_AQUA]):
        ax.plot(df["noise_level"], df[f"δa{k}"], marker="o", color=c, label=f"δa{k}")
    ax.set_xlabel("noise_level")
    ax.set_ylabel("Відносна похибка коефіцієнта")
    ax.set_title("Похибки оцінок коефіцієнтів залежно від рівня шуму")
    ax.legend()
    dm.save_fig(fig, IMG / "1_1_coef_errors.png")
