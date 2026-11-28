"""
Завдання 4.2 — вплив шуму на точність прогнозування процесу з нестаціонарним трендом
та нестаціонарними КГК (модель 4.21) на прикладі dataset авіапасажирів (1949–1960, 144 міс.).
Алгоритм 4.4 (алгоритм квазіперіодів, Лістинг 4.7): аналіз по 11 рокам, прогноз на 12-й рік.
Шум: рівномірний ±noise_level·mean(y), seed = 78363 + GN + SN.
Треба знайти мінімальний noise_level*, при якому відносне відхилення прогнозу > 20%.

ВИПРАВЛЕНО відносно Лістингу 4.7:
  * у лістингу тренд і КГК 12-го року обчислювались по РЕАЛЬНИХ даних 12-го року
    (прогноз «підглядав» у майбутнє). Тут усе оцінюється тільки по 11 рокам, а тренд
    на 12-й рік прогнозується структурною ідентифікацією (Алгоритм 4.4, крок 2);
  * шум генерується заново для кожного рівня, а не накопичується в циклі;
  * відхилення прогнозу рахуються від реальних (незашумлених) даних.

Завдання 4.4 (підвищеної складності) — точніший прогноз: повільний тренд відокремлюється
ФНЧ із доповненням до парної функції (тобто КГК = результат ФВЧ), а оператор D квазіперіоду —
сезонний індекс: КГК/тренд, усереднений за останні 3 роки, множиться на прогноз тренду.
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
DATA = Path(__file__).resolve().parents[1] / "avia_pass_comma.csv"
MY = 12  # місяців у квазіперіоді
NOISE_LEVELS = [0.0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
THRESHOLD = 0.2


def forecast_quasi_periods(y, t):
    """Алгоритм 4.4 (варіант посібника): КГК — диференціюванням–інтегруванням."""
    N = len(y)
    n_year = N // MY
    cgk0 = dm.deriv_antideriv(y, t, 2)
    cgk = np.zeros(N)
    cgk[N - len(cgk0):] = cgk0
    tr = y - cgk
    # Крок 2: прогноз тренду структурною ідентифікацією
    _, a_tr, n_tr, _ = dm.structure_identification(t, tr, 3, part=0.6)
    t_fc = np.arange(t[-1] + 1, t[-1] + MY + 1)
    tr_fc = dm.get_polinom(a_tr, t_fc)
    # Кроки 4–7: розмах та мінімум коливань КГК по роках -> поліноміальні моделі -> оператор D
    tn = MY * (np.arange(n_year) + 1)
    yrs = cgk[:n_year * MY].reshape(n_year, MY)
    _, a_ampl, _, _ = dm.structure_identification(tn, yrs.max(1) - yrs.min(1), 3, part=0.6)
    _, a_min, _, _ = dm.structure_identification(tn, yrs.min(1), 3, part=0.6)
    t_last = t[-MY:]
    hA_last, hA_fc = dm.get_polinom(a_ampl, t_last), dm.get_polinom(a_ampl, t_fc)
    hm_last, hm_fc = dm.get_polinom(a_min, t_last), dm.get_polinom(a_min, t_fc)
    cgk_fc = cgk[-MY:] * hA_fc / hA_last + hm_fc - hm_last
    return t_fc, tr_fc + cgk_fc, tr, tr_fc, cgk, cgk_fc, n_tr


def forecast_hpf(y, t, k_years=3):
    """Завдання 4.4: тренд — ФНЧ (0.5 циклу/рік) з доповненням до парної, КГК = y − тренд
    (тобто ФВЧ), прогноз тренду — структурна ідентифікація, КГК — сезонний індекс."""
    N = len(y)
    n_year = N // MY
    tr = dm.LF_trend(y, cutoff=n_year)               # n_year відліків 2N-спектра = 0.5 циклу/рік
    cgk = y - tr
    _, a_tr, n_tr, _ = dm.structure_identification(t, tr, 3, part=0.6)
    t_fc = np.arange(t[-1] + 1, t[-1] + MY + 1)
    tr_fc = dm.get_polinom(a_tr, t_fc)
    tr_last = tr[-k_years * MY:]
    if np.min(tr_last) > 0.2 * np.max(np.abs(tr_last)) and np.min(tr_fc) > 0:
        # мультиплікативний оператор D: амплітуда сезонності пропорційна рівню тренду
        ratio = (cgk / tr)[-k_years * MY:].reshape(k_years, MY).mean(0)
        cgk_fc = ratio * tr_fc
    else:
        # тренд близький до нуля (дуже сильний шум) — ділення на нього нестійке,
        # тому переходимо на адитивний оператор: середня форма КГК за останні роки
        cgk_fc = cgk[-k_years * MY:].reshape(k_years, MY).mean(0)
    return t_fc, tr_fc + cgk_fc, tr, tr_fc, cgk, cgk_fc, n_tr


def errors(y_true, y_fc, y_scale):
    d = y_true - y_fc
    return np.max(np.abs(d)), np.max(np.abs(d)) / np.max(y_scale), np.std(d) / np.max(y_scale)


def plot_case(t_all, y_real, y_noisy, res, title, path):
    t_fc, fc, tr, tr_fc, cgk, cgk_fc, n_tr = res
    na = len(tr)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    axes[0].plot(t_all[:na], y_noisy[:na], color=dm.C_NOISE, lw=1, label="Вхідний процес (11 років аналізу)")
    axes[0].plot(t_all, y_real, color=dm.C_BLUE, lw=1.4, label="Реальні дані")
    axes[0].plot(t_all[:na], tr, color=dm.C_AQUA, lw=1.6, label="Оцінка тренду g*(t)")
    axes[0].plot(t_fc, tr_fc, color=dm.C_AQUA, lw=1.6, ls="--", label=f"Прогноз тренду (поліном {n_tr}-го ст.)")
    axes[0].set_title(title)
    axes[1].plot(t_all[na - MY:na], cgk[-MY:], color=dm.C_BLUE, lw=1.4, label="КГК за 11-й рік")
    axes[1].plot(t_fc, cgk_fc, color=dm.C_ORANGE, lw=2, label="Прогноз КГК на 12-й рік")
    axes[1].set_title("Квазігармонійна компонента")
    axes[2].plot(t_all[-4 * MY:], y_real[-4 * MY:], color=dm.C_BLUE, lw=1.4, label="Реальні дані, останні 4 роки")
    axes[2].plot(t_fc, fc, color=dm.C_ORANGE, lw=2.2, ls="--", label="Прогноз на 12-й рік")
    axes[2].set_title("Прогноз")
    for ax in axes:
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlabel("t, місяці")
    axes[0].set_ylabel("тис. пасажирів")
    axes[2].set_ylabel("тис. пасажирів")
    dm.save_fig(fig, path)


if __name__ == "__main__":
    print("--------------------\nЗавдання 4.2 / 4.4\n--------------------")
    df_data = pd.read_csv(DATA, encoding="utf-8-sig")
    y_real = dm.changing_types(df_data.columns[1], df_data, False)
    N = len(y_real)
    t_all = np.arange(1, N + 1, dtype=float)
    na = N - MY
    print(f"Dataset: {N} місяців, аналіз {na} міс., прогноз {MY} міс.")

    rows, cases = [], {}
    for nl in NOISE_LEVELS:
        np.random.seed(78363 + GN + SN)
        noise_abs = nl * np.mean(y_real)
        y_noisy = y_real + np.random.uniform(-noise_abs, noise_abs, N)
        res_q = forecast_quasi_periods(y_noisy[:na], t_all[:na])
        res_h = forecast_hpf(y_noisy[:na], t_all[:na])
        eq = errors(y_real[na:], res_q[1], y_real)
        eh = errors(y_real[na:], res_h[1], y_real)
        cases[nl] = (y_noisy, res_q, res_h)
        rows.append({"noise_level": nl,
                     "max|Δ|, тис. (4.2)": eq[0], "δ max (4.2)": eq[1], "δ СКВ (4.2)": eq[2],
                     "max|Δ|, тис. (4.4)": eh[0], "δ max (4.4)": eh[1], "δ СКВ (4.4)": eh[2]})
        print(f"noise_level={nl:<6}: 4.2 δmax={eq[1]:.4e} δСКВ={eq[2]:.4e} | 4.4 δmax={eh[1]:.4e} δСКВ={eh[2]:.4e}")
    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_4_2_4_4")

    def first_above(col):
        a = df[df[col] > THRESHOLD]
        return float(a["noise_level"].iloc[0]) if len(a) else None

    nl_q, nl_h = first_above("δ max (4.2)"), first_above("δ max (4.4)")
    print(f"\nnoise_level* (4.2) = {nl_q};  noise_level* (4.4) = {nl_h}")
    lines = [f"noise_level* (алгоритм квазіперіодів, 4.2) = {nl_q}",
             f"noise_level* (ФВЧ + сезонний індекс, 4.4) = {nl_h}"]
    if nl_q is not None:
        r = df[df["noise_level"] == nl_q].iloc[0]
        lines.append(f"Для noise_level* = {nl_q}: max|Δ| = {r['max|Δ|, тис. (4.2)']:.4e} тис.; "
                     f"δ max = {r['δ max (4.2)']:.4e}; δ СКВ = {r['δ СКВ (4.2)']:.4e}")
    (RES / "protocol_4_2.txt").write_text("\n".join(lines), encoding="utf-8")

    plot_case(t_all, y_real, cases[0.0][0], cases[0.0][1], "4.2 — алгоритм квазіперіодів, noise_level = 0",
              IMG / "4_2_noise_0.png")
    if nl_q is not None:
        plot_case(t_all, y_real, cases[nl_q][0], cases[nl_q][1],
                  f"4.2 — алгоритм квазіперіодів, noise_level* = {nl_q}", IMG / "4_2_noise_star.png")
    plot_case(t_all, y_real, cases[0.0][0], cases[0.0][2], "4.4 — ФВЧ + сезонний індекс, noise_level = 0",
              IMG / "4_4_noise_0.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(NOISE_LEVELS))
    ax.plot(x, df["δ max (4.2)"] * 100, "o-", color=dm.C_BLUE, label="4.2 — квазіперіоди (Алгоритм 4.4)")
    ax.plot(x, df["δ max (4.4)"] * 100, "s--", color=dm.C_ORANGE, label="4.4 — ФВЧ + сезонний індекс")
    ax.axhline(THRESHOLD * 100, color=dm.C_RED, ls="--", lw=1.2, label="Поріг 20%")
    ax.set_xticks(x, [f"{v:g}" for v in NOISE_LEVELS])
    ax.set_yscale("log")
    ax.set_xlabel("noise_level (частка середнього значення процесу)")
    ax.set_ylabel("Макс. відносне відхилення прогнозу, %")
    ax.set_title("Точність прогнозу на 12-й рік")
    ax.legend()
    dm.save_fig(fig, IMG / "4_2_4_4_deviation_vs_noise.png")
