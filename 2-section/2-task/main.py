"""
Завдання 2.2 (підвищеної складності) — структурна ідентифікація з повним перебором
структур (табл. 2.3, Алгоритм 2.4) на розрідженій «справжній» моделі № 9:
    y = a0 + a3*t^3,   a = [10 + 0.05*SN, 0, 0, 0.5].
Головне питання: чи стійкіші рішення на розрідженій матриці до зростання шуму
порівняно з суцільними структурами (Завдання 2.1)?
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
N_DEG = 3
NOISE_LEVELS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
STRUCTURES = dm.get_structure(N_DEG)          # 0..15, індекс у списку = ступінь
CONTINUOUS = [1, 3, 7, 15]                    # суцільні структури (табл. 2.2) — для порівняння


def structure_name(model):
    s = STRUCTURES[model]
    terms = [("a0" if k == 0 else f"a{k}t" if k == 1 else f"a{k}t^{k}") for k in range(len(s)) if s[k]]
    return " + ".join(terms)


def select(t, y_exp, candidates):
    """Алгоритм 2.4: МНК по пробній вибірці на прорідженій матриці, вибір по контрольній,
    уточнення по всьому року, прогноз на місяць."""
    A0, B0 = dm.get_matrix_LSM(t[:N_PR], y_exp[:N_PR], N_DEG)
    ctrl = {}
    for model in candidates:
        A, B = dm.get_part_matrix_LSM(A0, B0, STRUCTURES[model])
        a = dm.coefficient_shift(np.linalg.solve(A, B), STRUCTURES[model])
        ctrl[model] = np.std(y_exp[N_PR:N_YEAR] - dm.get_polinom(a, t[N_PR:N_YEAR]))
    best = min(ctrl, key=ctrl.get)
    a_opt = dm.fit_structure(t[:N_YEAR], y_exp[:N_YEAR], STRUCTURES[best])
    return best, a_opt, ctrl


if __name__ == "__main__":
    print("--- Завдання 2.2: повний перебір структур ---")
    t = np.linspace(0, N_YEAR / N_ALL, N_ALL)
    a = np.array([10 + 0.05 * SN, 0, 0, 0.5])
    print(f"«Справжня» модель №9: y = {a[0]} + {a[3]}·t³")
    y = dm.get_polinom(a, t)

    rows, ctrl_table = [], []
    for noise_level in NOISE_LEVELS:
        np.random.seed(7319014)
        y_exp = y + np.random.normal(0, noise_level, size=N_ALL)
        best_f, a_f, ctrl = select(t, y_exp, range(1, 16))
        best_c, a_c, _ = select(t, y_exp, CONTINUOUS)
        fc_f = dm.get_polinom(a_f, t[N_YEAR:])
        fc_c = dm.get_polinom(a_c, t[N_YEAR:])
        rows.append({
            "σ шуму": noise_level,
            "структура (повний перебір)": f"№{best_f}: {structure_name(best_f)}",
            "вірна?": "так" if best_f == 9 else "ні",
            "СКВ прогнозу (повний)": np.std(y_exp[N_YEAR:] - fc_f),
            "відхил. від ідеалу (повний)": np.std(y[N_YEAR:] - fc_f),
            "структура (суцільні, 2.1)": f"№{best_c}: {structure_name(best_c)}",
            "відхил. від ідеалу (суцільні)": np.std(y[N_YEAR:] - fc_c),
        })
        ctrl_table.append({"σ шуму": noise_level, **{f"№{m}": ctrl[m] for m in range(1, 16)}})
        print(f"σ={noise_level:<6g} повний перебір: №{best_f:<2} ({structure_name(best_f)}), "
              f"суцільні: №{best_c} ({structure_name(best_c)})")

        if noise_level == 3.0:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(t[:N_YEAR], y_exp[:N_YEAR], ".", color=dm.C_NOISE, ms=3, label="Дані (рік)")
            ax.plot(t[N_YEAR:], y_exp[N_YEAR:], ".", color=dm.C_RED, ms=3, label="Дані періоду прогнозу")
            ax.plot(t, y, color=dm.C_BLUE, label="Справжня модель №9")
            ax.plot(t, dm.get_polinom(a_f, t), color=dm.C_ORANGE, ls="--",
                    label=f"Повний перебір: №{best_f}")
            ax.plot(t, dm.get_polinom(a_c, t), color=dm.C_VIOLET, ls=":", lw=2.4,
                    label=f"Суцільні структури: №{best_c}")
            ax.axvline(t[N_PR], color=dm.AXIS, ls="--", lw=1)
            ax.axvline(t[N_YEAR], color=dm.AXIS, ls="--", lw=1)
            ax.set_title("Повний перебір структур проти суцільних, σ = 3.0")
            ax.set_xlabel("t")
            ax.set_ylabel("y(t)")
            ax.legend()
            dm.save_fig(fig, IMG / "2_2_forecast_sigma_3.png")

    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_2_2")
    dm.save_table(pd.DataFrame(ctrl_table), RES / "table_2_2_control_std", floatfmt=".3g")
    print("\n", df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    nz = df["σ шуму"] > 0
    ax.loglog(df["σ шуму"][nz], df["відхил. від ідеалу (повний)"][nz], "o-", color=dm.C_ORANGE,
              label="Повний перебір (Алгоритм 2.4)")
    ax.loglog(df["σ шуму"][nz], df["відхил. від ідеалу (суцільні)"][nz], "s--", color=dm.C_VIOLET,
              label="Суцільні структури (табл. 2.2)")
    ax.set_xlabel("σ шуму")
    ax.set_ylabel("СКВ прогнозу від справжньої моделі")
    ax.set_title("Стійкість прогнозу до шуму")
    ax.legend()
    dm.save_fig(fig, IMG / "2_2_stability.png")
