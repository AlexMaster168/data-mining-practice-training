"""
Завдання 3.2 — фільтрація сигналу на фоні шуму у просторі ДПФ (п. 3.3, Лістинг 3.4):
ФНЧ + ФВЧ, koef_noise = 5. Частота зрізу ФНЧ: F_LF = f2·(1 + Δf), Δf = 0.05…0.50.
ФВЧ: F_HF = f0·(1 − 0.05) (фіксована, симетричний запас 5% нижче найнижчої частоти).
Якість — Алгоритм 3.2: σ[Δy] та δy = σ[Δy] / max|y_noise|.

Завдання 3.3 (підвищеної складності) — те саме через scipy.signal.butter
(смуговий фільтр Баттерворта, двонаправлена фільтрація sosfiltfilt без фазового зсуву),
порівняння з 3.2.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import dm_library as dm
from signal_model import make_signal, deviation, SAMPLES_PER_SECOND

GN, SN = dm.GN, dm.SN
IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
FS = SAMPLES_PER_SECOND
KOEF_NOISE = 5
HF_MARGIN = 0.05
BUTTER_ORDER = 4


def butter_band(y, f_low, f_high, order=BUTTER_ORDER):
    sos = signal.butter(order, [f_low, f_high], btype="bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, y)


def plot_result(t, y, y_noise, y_est, title, path):
    f = np.fft.rfftfreq(len(y), 1 / FS)
    s_in = np.abs(np.fft.rfft(y_noise)) / len(y)
    s_out = np.abs(np.fft.rfft(y_est)) / len(y)
    n = int(0.03 * FS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    axes[0, 0].plot(t[:n], y_noise[:n], color=dm.C_NOISE, lw=0.7, label="Сигнал + шум")
    axes[0, 0].plot(t[:n], y[:n], color=dm.C_BLUE, lw=1.6, label="Сигнал без шуму")
    axes[0, 0].set_title("Вхідний процес")
    axes[0, 1].plot(t[:n], y[:n], color=dm.C_BLUE, lw=1.6, label="Сигнал без шуму")
    axes[0, 1].plot(t[:n], y_est[:n], color=dm.C_ORANGE, lw=1.2, ls="--", label="Результат фільтрації")
    axes[0, 1].set_title("Ідеальна модель і оцінка")
    band = (f >= 150) & (f <= 550)
    axes[1, 0].plot(f[band], s_in[band], color=dm.C_VIOLET, lw=0.9)
    axes[1, 0].set_title("|S(f)| до фільтрації")
    axes[1, 1].plot(f[band], s_out[band], color=dm.C_VIOLET, lw=0.9)
    axes[1, 1].set_title("|S(f)| після фільтрації")
    for ax in axes[0]:
        ax.set_xlabel("t, с")
        ax.legend(loc="upper right", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("f, Гц")
    fig.suptitle(title, fontweight="bold")
    dm.save_fig(fig, path)


if __name__ == "__main__":
    print("------------------\nЗавдання 3.2 / 3.3\n------------------")
    t, y, y_noise, A, F, noise_level = make_signal(GN, SN, KOEF_NOISE)
    f_hf = F[0] * (1 - HF_MARGIN)
    print(f"A = {A}, F = {np.round(F, 2)} Гц, noise_level = {noise_level}, F_HF = {f_hf:.2f} Гц")

    sigma_raw, d_raw = deviation(y, y_noise, y_noise)
    print(f"Без фільтрації: σ[Δy] = {sigma_raw:.4e}, δy = {d_raw:.4e}")

    rows = []
    for df_ in np.round(np.arange(0.05, 0.501, 0.05), 2):
        f_lf = F[2] * (1 + df_)
        s_fft, d_fft = deviation(y, dm.fft_band_filter(y_noise, FS, f_low=f_hf, f_high=f_lf), y_noise)
        s_bw, d_bw = deviation(y, butter_band(y_noise, f_hf, f_lf), y_noise)
        rows.append({"Δf": df_, "F_LF, Гц": f_lf,
                     "σ[Δy] ДПФ (3.2)": s_fft, "δy ДПФ (3.2)": d_fft,
                     "σ[Δy] Butterworth (3.3)": s_bw, "δy Butterworth (3.3)": d_bw})
    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_3_2_3_3")
    print(df.to_string(index=False))

    best = df.loc[df["σ[Δy] ДПФ (3.2)"].idxmin()]
    best_bw = df.loc[df["σ[Δy] Butterworth (3.3)"].idxmin()]
    print(f"\nОптимум ДПФ: Δf* = {best['Δf']}, F_LF* = {best['F_LF, Гц']:.2f} Гц, "
          f"σ = {best['σ[Δy] ДПФ (3.2)']:.4e}, δy = {best['δy ДПФ (3.2)']:.4e}")
    print(f"Оптимум Butterworth: Δf* = {best_bw['Δf']}, σ = {best_bw['σ[Δy] Butterworth (3.3)']:.4e}")

    y_best = dm.fft_band_filter(y_noise, FS, f_low=f_hf, f_high=best["F_LF, Гц"])
    st = dm.deviation_stats(y, y_best)
    protocol = (f"F_LF* = {best['F_LF, Гц']:.2f} Гц; F_HF = {f_hf:.2f} Гц\n"
                f"M[Δy] = {st['mean']:.4e}; D[Δy] = {st['var']:.4e}; σ[Δy] = {st['std']:.4e}; "
                f"max|Δy| = {st['max_abs']:.4e}; δy = {best['δy ДПФ (3.2)']:.4e}")
    (RES / "protocol_3_2.txt").write_text(protocol, encoding="utf-8")
    print(protocol)

    plot_result(t, y, y_noise, y_best,
                f"Завдання 3.2 — ДПФ-фільтр ФНЧ+ФВЧ, F_LF* = {best['F_LF, Гц']:.1f} Гц", IMG / "3_2_best.png")
    plot_result(t, y, y_noise, butter_band(y_noise, f_hf, best_bw["F_LF, Гц"]),
                f"Завдання 3.3 — Butterworth {BUTTER_ORDER}-го порядку, F_LF* = {best_bw['F_LF, Гц']:.1f} Гц",
                IMG / "3_3_butter_best.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(df["Δf"], df["δy ДПФ (3.2)"] * 100, "o-", color=dm.C_BLUE, label="ДПФ-фільтр (3.2)")
    ax.plot(df["Δf"], df["δy Butterworth (3.3)"] * 100, "s--", color=dm.C_ORANGE,
            label=f"Butterworth, порядок {BUTTER_ORDER} (3.3)")
    ax.set_xlabel("Δf  (F_LF = f2·(1+Δf))")
    ax.set_ylabel("Відносне відхилення δy, %")
    ax.set_title("Точність фільтрації від частоти зрізу ФНЧ")
    ax.legend()
    dm.save_fig(fig, IMG / "3_2_3_3_deviation_vs_cutoff.png")
