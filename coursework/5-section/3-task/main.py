"""
Завдання 5.3 (підвищеної складності) — автокореляційна функція трикутного імпульсу.

1) Енергетична АКФ R(τ) = ∫ s(t) s(t+τ) dt, нормована на R(0): чисельно (np.correlate)
   та аналітично. Для трикутного імпульсу півширини T (s(t) = 1 − |t|/T при |t| < T):
       R(τ)/R(0) = 1 − 1.5 u² + 0.75 u³,      u = |τ|/T ≤ 1
       R(τ)/R(0) = 0.25 (2 − u)³,              1 ≤ u ≤ 2
       R(τ) = 0,                                u > 2
2) Нормована (Пірсонівська) кореляційна функція за Алгоритмом 5.2 (кругова згортка,
   dm.circular_roll) та її швидкий аналог через ШПФ (Алгоритм 5.3, dm.furie_roll).
Для порівняння показані АКФ прямокутного та пилоподібного імпульсів.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
T = 1.0
DT = 0.01
t = np.arange(-4, 4 + DT / 2, DT)


def acf_energy(s):
    r = np.correlate(s, s, mode="full") * DT
    tau = (np.arange(len(r)) - (len(s) - 1)) * DT
    return tau, r / r.max()


def acf_triangle_theory(tau):
    u = np.abs(tau) / T
    return np.where(u <= 1, 1 - 1.5 * u ** 2 + 0.75 * u ** 3, np.where(u <= 2, 0.25 * (2 - u) ** 3, 0.0))


if __name__ == "__main__":
    print("------------------\nЗавдання 5.3\n------------------")
    pulses = {
        "Трикутний": np.where(np.abs(t) < T, 1 - np.abs(t) / T, 0.0),
        "Прямокутний": np.where(np.abs(t) < T, 1.0, 0.0),
        "Пилоподібний": np.where((t >= -T) & (t < T), (t + T) / (2 * T), 0.0),
    }
    tri = pulses["Трикутний"]
    tau, r_num = acf_energy(tri)
    r_th = acf_triangle_theory(tau)
    err = np.max(np.abs(r_num - r_th))
    print(f"Максимальне відхилення чисельної АКФ від аналітичної: {err:.2e}")

    roll = dm.circular_roll(tri, tri)
    roll_fft = dm.furie_roll(tri, tri)
    print(f"Розбіжність Алгоритму 5.2 і 5.3 (ШПФ): {np.max(np.abs(roll - roll_fft)):.2e}")
    lag = np.arange(len(t)) * DT
    lag = np.where(lag > lag[-1] / 2, lag - lag[-1] - DT, lag)  # циклічні зсуви -> ±τ
    order = np.argsort(lag)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(t, tri, color=dm.C_BLUE)
    axes[0].set_title("Трикутний імпульс s(t)")
    axes[0].set_xlabel("t")
    axes[1].plot(tau, r_th, color=dm.C_BLUE, lw=3, alpha=0.45, label="Аналітична формула")
    axes[1].plot(tau, r_num, color=dm.C_ORANGE, lw=1.4, ls="--", label="Чисельно (np.correlate)")
    axes[1].set_xlim(-3, 3)
    axes[1].set_title("Енергетична АКФ R(τ)/R(0)")
    axes[1].set_xlabel("τ")
    axes[1].legend()
    axes[2].plot(lag[order], roll[order], color=dm.C_AQUA, lw=3, alpha=0.5, label="Алгоритм 5.2 (кругова згортка)")
    axes[2].plot(lag[order], roll_fft[order], color=dm.C_VIOLET, lw=1.3, ls="--", label="Алгоритм 5.3 (ШПФ)")
    axes[2].set_xlim(-3, 3)
    axes[2].set_title("Нормована кореляційна функція")
    axes[2].set_xlabel("τ")
    axes[2].legend(fontsize=7.5)
    dm.save_fig(fig, IMG / "5_3_triangle_acf.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    rows = []
    for (name, s), c in zip(pulses.items(), (dm.C_BLUE, dm.C_ORANGE, dm.C_AQUA)):
        tau_s, r_s = acf_energy(s)
        axes[0].plot(t, s, color=c, label=name)
        axes[1].plot(tau_s, r_s, color=c, label=name)
        half = tau_s[(r_s >= 0.5)]
        rows.append({"імпульс": name, "ширина АКФ на рівні 0.5": half.max() - half.min(),
                     "носій АКФ": 2 * tau_s[r_s > 1e-9].max()})
    axes[0].set_title("Імпульси")
    axes[0].set_xlim(-2, 2)
    axes[1].set_title("Нормовані АКФ")
    axes[1].set_xlim(-3, 3)
    for ax in axes:
        ax.legend()
    dm.save_fig(fig, IMG / "5_3_pulses_compare.png")
    dm.save_table(pd.DataFrame(rows), RES / "table_5_3", floatfmt=".3f")
    print(pd.DataFrame(rows).to_string(index=False))
