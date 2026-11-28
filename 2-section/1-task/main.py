"""
Завдання 2.1 — структурна ідентифікація та прогнозування на множині моделей
із суцільним заповненням позицій (табл. 2.2): поліноми 0, 1, 2, 3 ступеня.
Алгоритм 2.1 (вибір структури по контрольній вибірці) + Алгоритм 2.3 (уточнення
параметрів по всій вибірці «вчора+сьогодні» та прогноз на «завтра»).

Дані (Лістинг 2.3): рік = 365 відліків, прогноз = 30 відліків (місяць),
пробна вибірка = 0.6 року, контрольна = решта року.
a = [10 + 0.05*SN, 1 + 0.1*SN, 0.2 + 0.01*GN, 0.5],  sigma = noise_level.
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

N_YEAR = 365
N_PR = int(0.6 * N_YEAR)
N_MONTH = 30
N_ALL = N_YEAR + N_MONTH
M_MAX = 3
NOISE_LEVELS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def solve_task(t, y_exp, y_ideal):
    """Алгоритми 2.1 + 2.3 на поліномах ступеня 0..M_MAX."""
    t_pr, y_pr = t[:N_PR], y_exp[:N_PR]
    t_ctrl, y_ctrl = t[N_PR:N_YEAR], y_exp[N_PR:N_YEAR]
    a_c = np.zeros((M_MAX + 1, M_MAX + 1))
    ctrl_std = np.zeros(M_MAX + 1)
    for m in range(M_MAX + 1):
        a_c[m, :m + 1] = np.polyfit(t_pr, y_pr, m)[::-1]          # Крок 2: МНК по пробній
        ctrl_std[m] = np.std(y_ctrl - dm.get_polinom(a_c[m], t_ctrl))  # Кроки 3–4
    m_opt = int(np.argmin(ctrl_std))
    # Алгоритм 2.3: уточнення параметрів оптимальної моделі по всьому року та прогноз
    a_opt = np.zeros(M_MAX + 1)
    a_opt[:m_opt + 1] = np.polyfit(t[:N_YEAR], y_exp[:N_YEAR], m_opt)[::-1]
    y_fc = dm.get_polinom(a_opt, t[N_YEAR:])
    fc_std = np.std(y_exp[N_YEAR:] - y_fc)                 # СКВ прогнозу відносно даних
    fc_std_ideal = np.std(y_ideal[N_YEAR:] - y_fc)         # відносно ідеальної моделі
    return a_c, ctrl_std, m_opt, a_opt, fc_std, fc_std_ideal


def plot_case(t, y, y_exp, a_c, m_opt, a_opt, sigma, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t[:N_PR], y_exp[:N_PR], ".", color=dm.C_NOISE, ms=3, label="Пробна вибірка")
    ax.plot(t[N_PR:N_YEAR], y_exp[N_PR:N_YEAR], ".", color="#8a8a8a", ms=3, label="Контрольна вибірка")
    ax.plot(t[N_YEAR:], y_exp[N_YEAR:], ".", color=dm.C_RED, ms=3, label="Дані періоду прогнозу")
    ax.plot(t, y, color=dm.C_BLUE, lw=2, label="Ідеальна модель")
    # «віяло прогнозів» моделей, ідентифікованих по пробній вибірці
    for m, c in zip(range(M_MAX + 1), [dm.C_AQUA, dm.C_YELLOW, dm.C_MAGENTA, dm.C_VIOLET]):
        ax.plot(t[N_PR:N_YEAR], dm.get_polinom(a_c[m], t[N_PR:N_YEAR]), color=c, lw=1.2,
                ls=":", label=f"Модель ступеня {m} (віяло прогнозів)")
    ax.plot(t[N_YEAR:], dm.get_polinom(a_opt, t[N_YEAR:]), color=dm.C_ORANGE, lw=3,
            label=f"Прогноз оптимальною моделлю (ступінь {m_opt})")
    for x in (t[N_PR], t[N_YEAR]):
        ax.axvline(x, color=dm.AXIS, lw=1, ls="--")
    ax.set_title(f"Структурна ідентифікація та прогноз, σ шуму = {sigma}")
    ax.set_xlabel("t (умовний час, 1 = 395 відліків)")
    ax.set_ylabel("y(t)")
    ax.legend(ncol=2, fontsize=8)
    dm.save_fig(fig, path)


if __name__ == "__main__":
    print("--- Завдання 2.1: структурна ідентифікація та прогнозування ---")
    t = np.linspace(0, N_YEAR / N_ALL, N_ALL)
    a = np.array([10 + 0.05 * SN, 1 + 0.1 * SN, 0.2 + 0.01 * GN, 0.5])
    print(f"Варіант GN={GN}, SN={SN}; коефіцієнти моделі без шумів: {a}")
    y = dm.get_polinom(a, t)

    rows = []
    for idx, noise_level in enumerate(NOISE_LEVELS, 1):
        sigma = noise_level
        np.random.seed(7319014)
        y_exp = y + np.random.normal(0, sigma, size=N_ALL)
        a_c, ctrl_std, m_opt, a_opt, fc_std, fc_ideal = solve_task(t, y_exp, y)

        print(f"\nσ = {sigma:.3e}. МНК-оцінки по пробній вибірці:")
        for m in range(M_MAX + 1):
            print(f"  {m} {np.array2string(a_c[m], precision=5)}  СКВ на контролі: {ctrl_std[m]:.4e}")
        print(f"  найкраща модель — ступінь {m_opt}; СКВ прогнозу: {fc_std:.4e}")

        rows.append({"№": idx, "σ шуму": sigma,
                     **{f"СКВ контр. (ст.{m})": ctrl_std[m] for m in range(M_MAX + 1)},
                     "оптим. ступінь": m_opt,
                     "a0*": a_opt[0], "a1*": a_opt[1], "a2*": a_opt[2], "a3*": a_opt[3],
                     "СКВ прогнозу": fc_std, "СКВ прогнозу від ідеалу": fc_ideal})
        if sigma in (0.03, 0.3, 3.0, 100.0):
            plot_case(t, y, y_exp, a_c, m_opt, a_opt, sigma, IMG / f"2_1_forecast_sigma_{sigma:g}.png")

    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_2_1")
    print("\n", df.to_string(index=False))

    # Підсумковий графік: оптимальна структура та точність прогнозу від рівня шуму
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(NOISE_LEVELS))
    ax1.step(x, df["оптим. ступінь"], where="mid", color=dm.C_BLUE)
    ax1.plot(x, df["оптим. ступінь"], "o", color=dm.C_BLUE, ms=7)
    ax1.set_xticks(x, [f"{v:g}" for v in NOISE_LEVELS], rotation=45)
    ax1.set_yticks(range(M_MAX + 1))
    ax1.set_xlabel("σ шуму")
    ax1.set_ylabel("Ступінь оптимального полінома")
    ax1.set_title("Спрощення структури зі зростанням шуму")
    nz = df["σ шуму"] > 0
    ax2.loglog(df["σ шуму"][nz], df["СКВ прогнозу"][nz], "o-", color=dm.C_ORANGE, label="СКВ прогнозу")
    ax2.loglog(df["σ шуму"][nz], df["σ шуму"][nz], "--", color=dm.INK_2, lw=1.2, label="СКВ шуму (σ)")
    ax2.set_xlabel("σ шуму")
    ax2.set_ylabel("СКВ")
    ax2.set_title("Похибка прогнозу ≈ рівень шуму")
    ax2.legend()
    dm.save_fig(fig, IMG / "2_1_summary.png")
