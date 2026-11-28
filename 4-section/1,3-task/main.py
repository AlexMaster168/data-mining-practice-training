"""
Завдання 4.1 — вплив шуму на точність оцінювання моделі
    y(t) = a0 + a1 t + a2 t^2 + a3 t^3 + Σ sin(2π F_k t) + ξ(t)
комплексним алгоритмом (Лістинг 4.4): доповнення до парної функції -> ДПФ -> ФНЧ ->
зворотне ДПФ -> декомпозиція диференціюванням–інтегруванням (Алгоритм 4.3, n = 2).
Треба знайти мінімальний noise_level*, при якому відносне відхилення оцінки моделі > 20%.

Завдання 4.3 (підвищеної складності) — усі розрахунки в циклі по noise_level
та автоматичний вивід графіків для noise_level* (реалізовано тут же).

ВИПРАВЛЕНО відносно Лістингу 4.4 посібника:
  * PI2 = np.pi -> 2π (у лістингу частоти фактично були вдвічі меншими);
  * для подвоєного (2N) масиву крок частоти дорівнює 1/(2·SECONDS), а не 1/SECONDS —
    інакше реальна частота зрізу ФНЧ вдвічі нижча за задану і зрізає гармоніку f2;
  * відхилення рахуються по модулю (max|Δy|), а не як max(Δy) зі знаком.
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

SAMPLES_PER_SECOND = 4000
SECONDS = 1
NS = SAMPLES_PER_SECOND * SECONDS
F_LFF = 50  # частота зрізу ФНЧ, Гц
NOISE_LEVELS = [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]
THRESHOLD = 0.2


def model():
    t = np.linspace(0, SECONDS, NS)
    An = np.array([1 + GN * 0.1, 20 - 0.05 * SN, 10 + 0.01 * SN, 5 + 0.002 * SN])
    Fn = np.array([10.0, 17.0, 24.0]) * (1 + 0.01 * SN) / SECONDS
    g = dm.get_polinom(An, t)
    p = np.sum(np.sin(2 * np.pi * Fn[:, None] * t[None, :]), axis=0)
    return t, An, Fn, g, p


def solve(t, g, p, noise_level):
    y0 = g + p
    np.random.seed(78363 + GN)
    y = y0 + np.random.uniform(-noise_level, noise_level, NS)
    y2 = dm.even_extension(y)                       # Алгоритм 4.2, кроки 1–2
    spy = np.fft.rfft(y2) / NS
    s_re_max, s_im_max = np.max(np.abs(spy.real)), np.max(np.abs(spy.imag))
    m_lff = int(F_LFF * 2 * SECONDS)                 # індекс частоти зрізу у спектрі 2N-масиву
    spy[m_lff:] = 0
    yF = np.fft.irfft(spy, n=2 * NS)[:NS] * NS       # оцінка всієї моделі
    cgk = dm.deriv_antideriv(yF, t, 2)               # оцінка КГК p*(t)
    N1 = len(cgk)
    tr = yF[:N1] - cgk                               # оцінка тренду g*(t)
    ym = np.max(np.abs(y0))
    return {
        "y": y, "yF": yF, "cgk": cgk, "tr": tr, "N1": N1,
        "δ моделі": np.max(np.abs(y0 - yF)) / ym,
        "δ моделі (СКВ)": np.std(y0 - yF) / ym,
        "δ КГК": np.max(np.abs(cgk - p[:N1])) / ym,
        "δ тренду": np.max(np.abs(tr - g[:N1])) / ym,
        "Im/Re спектру": s_im_max / s_re_max,
    }


def plot_case(t, g, p, r, noise_level, path):
    y0 = g + p
    N1 = r["N1"]
    nt = int(0.5 * NS)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    axes[0].plot(t[:nt], r["y"][:nt], color=dm.C_NOISE, lw=0.7, label=f"y(t) = y0(t) + ξ(t), noise_level = {noise_level}")
    axes[0].plot(t[:nt], y0[:nt], color=dm.C_BLUE, lw=1.8, label="Ідеальна модель y0(t) = g(t) + p(t)")
    axes[0].plot(t[:nt], r["yF"][:nt], color=dm.C_ORANGE, lw=1.4, ls="--", label="Оцінка моделі y*(t) після ФНЧ")
    axes[0].set_title(f"Модель і її оцінка; δ = {r['δ моделі'] * 100:.1f}%")
    axes[1].plot(t[:N1], p[:N1], color=dm.C_BLUE, lw=1.6, label="Ідеальна КГК p(t)")
    axes[1].plot(t[:N1], r["cgk"], color=dm.C_ORANGE, lw=1.2, ls="--", label="Оцінка КГК p*(t)")
    axes[1].set_title(f"Сума гармонійних компонент; δ = {r['δ КГК'] * 100:.1f}%")
    axes[2].plot(t[:N1], g[:N1], color=dm.C_BLUE, lw=1.6, label="Ідеальний тренд g(t)")
    axes[2].plot(t[:N1], r["tr"], color=dm.C_ORANGE, lw=1.2, ls="--", label="Оцінка тренду g*(t)")
    axes[2].set_title(f"Повільний тренд; δ = {r['δ тренду'] * 100:.1f}%")
    for ax in axes:
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlabel("t, с")
    dm.save_fig(fig, path)


if __name__ == "__main__":
    print("-------------------------------\nЗавдання 4.1 / 4.3\n-------------------------------")
    t, An, Fn, g, p = model()
    print(f"Коефіцієнти тренду: {np.round(An, 4)}; частоти КГК: {np.round(Fn, 3)} Гц")

    rows, runs = [], {}
    for nl in NOISE_LEVELS:
        r = solve(t, g, p, nl)
        runs[nl] = r
        rows.append({"noise_level": nl, **{k: r[k] for k in
                     ("δ моделі", "δ моделі (СКВ)", "δ КГК", "δ тренду", "Im/Re спектру")}})
        print(f"noise_level={nl:6}: δ моделі={r['δ моделі']:.4e}, δ КГК={r['δ КГК']:.4e}, "
              f"δ тренду={r['δ тренду']:.4e}")
    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_4_1")

    above = df[df["δ моделі"] > THRESHOLD]
    nl_star = float(above["noise_level"].iloc[0]) if len(above) else None
    print(f"\nnoise_level* (δ моделі > {THRESHOLD:.0%}) = {nl_star}")
    if nl_star is not None:
        r = runs[nl_star]
        protocol = "\n".join(f"{k} = {r[k]:.5e}" for k in
                             ("δ моделі", "δ моделі (СКВ)", "δ КГК", "δ тренду", "Im/Re спектру"))
        (RES / "protocol_4_1.txt").write_text(f"noise_level* = {nl_star}\n{protocol}", encoding="utf-8")
        print(protocol)
        plot_case(t, g, p, r, nl_star, IMG / "4_1_noise_star.png")
    plot_case(t, g, p, runs[1.0], 1.0, IMG / "4_1_noise_1.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for col, c, mk in (("δ моделі", dm.C_BLUE, "o"), ("δ КГК", dm.C_ORANGE, "s"), ("δ тренду", dm.C_AQUA, "^")):
        ax.loglog(df["noise_level"], df[col], marker=mk, color=c, label=col)
    ax.axhline(THRESHOLD, color=dm.C_RED, ls="--", lw=1.2, label="Поріг 20%")
    if nl_star:
        ax.axvline(nl_star, color=dm.INK_2, ls=":", lw=1.2)
        ax.annotate(f"noise_level* = {nl_star:g}", (nl_star, THRESHOLD), xytext=(6, -16),
                    textcoords="offset points", fontsize=8.5, color=dm.INK)
    ax.set_xlabel("noise_level")
    ax.set_ylabel("Відносне відхилення (max)")
    ax.set_title("Точність оцінок залежно від рівня шуму")
    ax.legend()
    dm.save_fig(fig, IMG / "4_1_deviation_vs_noise.png")
