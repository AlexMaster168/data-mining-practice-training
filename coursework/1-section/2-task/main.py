"""
Завдання 1.2 — параметрична ідентифікація експоненційної моделі (1.20): y(t) = a + exp(b*t).

Варіант: a = 50 + 2*GN + SN,  b = 0.01 + 0.00025*SN,  t = 0..100 з кроком 1
Шум: нормальний, y_max = |max|y| - a|,  sigma = noise_level * y_max / 3
Рівні шуму: 0.1, 0.15, 0.2, 0.25
Метод: Алгоритм 1.1 (оцінка a з початкової точки, логарифмування, МНК для b).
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


def identify_exp(t, y, n_start=5):
    """Алгоритм 1.1.
    Крок 1: зсув часу t~ = t - t*  (тут t* = 0).
    Крок 2: a = y(t~=0) - 1. Одна зашумлена точка дає дуже грубу оцінку, тому y0 оцінюється
            МНК-прямою по перших n_start точках (екстраполяція на t=0) — це те саме значення
            y(0), але стійке до шуму.
    Кроки 3–7: z = ln(y - a) = b*t~,  b = Σ z t~ / Σ t~^2 (тільки точки, де y - a > 0)."""
    tt = t - t[0]
    y0 = np.polyval(np.polyfit(tt[:n_start], y[:n_start], 1), 0.0)
    a_est = y0 - 1.0
    y_hat = y - a_est
    ok = y_hat > 0
    z = np.log(y_hat[ok])
    b_est = np.sum(z * tt[ok]) / np.sum(tt[ok] ** 2)
    return a_est, b_est, ok.sum()


if __name__ == "__main__":
    print("------------------\nЗавдання 1.2\n------------------")
    a = 50 + GN * 2 + SN
    b = 0.01 + SN * 0.00025
    print(f"Варіант GN={GN}, SN={SN}. Ідеальна модель: a = {a}, b = {b}")

    t = np.arange(0.0, 101.0, 1.0)
    N = len(t)
    y = dm.exp_model(a, b, t)
    noise_levels = [0.1, 0.15, 0.2, 0.25]

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, noise_level in zip(axes.ravel(), noise_levels):
        y_max = abs(np.max(np.abs(y)) - a)
        sigma = noise_level * y_max / 3
        np.random.seed(7319014)
        y_exp = y + np.random.normal(0, sigma, size=N)

        a_est, b_est, n_used = identify_exp(t, y_exp)
        y_appr = dm.exp_model(a_est, b_est, t)
        st = dm.deviation_stats(y, y_appr)
        da, db = abs((a - a_est) / a), abs((b - b_est) / b)
        print(f"\nnoise_level={noise_level}: sigma={sigma:.4f}; a*={a_est:.4f} (δ={da:.3e}), "
              f"b*={b_est:.6f} (δ={db:.3e}); використано точок: {n_used}/{N}; СКВ Δy={st['std']:.4e}")
        rows.append({"noise_level": noise_level, "sigma": sigma, "a*": a_est, "b*": b_est,
                     "δa": da, "δb": db, "M[Δy]": st["mean"], "max|Δy|": st["max_abs"],
                     "σ[Δy]": st["std"]})

        ax.plot(t, y_exp, color=dm.C_NOISE, lw=1, marker="o", ms=2.5, label="Зашумлені дані")
        ax.plot(t, y, color=dm.C_BLUE, label="Ідеальна модель")
        ax.plot(t, y_appr, color=dm.C_ORANGE, ls="--", label="Ідентифікована модель")
        ax.set_title(f"noise_level = {noise_level}  (σ = {sigma:.3f})")
        ax.set_ylabel("y(t)")
    for ax in axes[1]:
        ax.set_xlabel("t")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Завдання 1.2 — ідентифікація моделі y = a + exp(b·t) (Алгоритм 1.1)",
                 fontweight="bold")
    dm.save_fig(fig, IMG / "1_2_exp_model.png")

    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_1_2")
    print("\n", df.to_string(index=False))
