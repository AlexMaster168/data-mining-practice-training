"""
Завдання 3.1 — пошук прихованих періодичностей у сумі трьох гармонік на фоні
рівномірного шуму (п. 3.2). koef_noise змінюється від 15 до 60 з кроком 5;
треба знайти, з якого рівня шуму частотні складові вже не видно візуально.

Окрім суто візуальної оцінки, для кожного рівня шуму обчислюється об'єктивний
критерій видимості — відношення «пік/шум» (ВПШ):
    ВПШ = min(|S(f_k)|) / max(|S(f)| поза околом f_k у смузі 20…1000 Гц).
ВПШ > 1 — усі три піки вищі за найвищий викид шуму, отже їх видно на графіку.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm
from signal_model import make_signal, NS, SAMPLES_PER_SECOND

GN, SN = dm.GN, dm.SN
IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
F_MIN, F_MAX = 20, 1000


def spectrum(y_noise):
    sp = np.abs(np.fft.rfft(y_noise)) / NS
    f = np.fft.rfftfreq(NS, d=1 / SAMPLES_PER_SECOND)
    return f, sp


def peak_to_noise(f, sp, F, guard=3.0):
    band = (f >= F_MIN) & (f <= F_MAX)
    near = np.zeros_like(band)
    peaks = []
    for fk in F:
        win = np.abs(f - fk) <= guard
        near |= win
        peaks.append(sp[win].max())
    return min(peaks) / sp[band & ~near].max()


def plot_case(t, y, y_noise, f, sp, F, koef, ratio, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5))
    n = int(0.03 * SAMPLES_PER_SECOND)  # 30 мс у часовій області
    ax1.plot(t[:n], y_noise[:n], color=dm.C_NOISE, lw=0.8, label="Сигнал + шум")
    ax1.plot(t[:n], y[:n], color=dm.C_BLUE, lw=1.8, label="Сигнал без шуму")
    ax1.set_xlabel("t, с")
    ax1.set_ylabel("y(t)")
    ax1.set_title(f"Часова область, koef_noise = {koef}")
    ax1.legend(loc="upper right")
    band = (f >= F_MIN) & (f <= F_MAX)
    ax2.plot(f[band], sp[band], color=dm.C_VIOLET, lw=0.9, label="Амплітудний спектр |S(f)|")
    for fk in F:
        ax2.axvline(fk, color=dm.C_ORANGE, lw=1, ls=":", alpha=0.9)
    ax2.plot([], [], color=dm.C_ORANGE, ls=":", label="Частоти f0, f1, f2 ідеальної моделі")
    ax2.set_xlabel("f, Гц")
    ax2.set_ylabel("|S(f)|")
    ax2.set_title(f"Частотна область — відношення пік/шум = {ratio:.2f}")
    ax2.legend(loc="upper right")
    dm.save_fig(fig, path)


if __name__ == "__main__":
    print("------------------\nЗавдання 3.1\n------------------")
    rows = []
    grid = list(range(15, 61, 5))
    extended = list(range(65, 151, 5))  # продовження дослідження за межі завдання
    spectra = {}
    for koef in grid + extended:
        t, y, y_noise, A, F, noise_level = make_signal(GN, SN, koef)
        f, sp = spectrum(y_noise)
        ratio = peak_to_noise(f, sp, F)
        rows.append({"koef_noise": koef, "noise_level": noise_level, "ВПШ": ratio,
                     "у межах завдання": "так" if koef <= 60 else "дод.",
                     "піки видно": "так" if ratio > 1.2 else ("на межі" if ratio > 1.0 else "ні")})
        spectra[koef] = (t, y, y_noise, f, sp, F, ratio)
        print(f"koef_noise={koef:3d}, noise_level={noise_level:5.0f}, ВПШ={ratio:.3f}")

    A, F = make_signal(GN, SN, 0)[3:5]
    print(f"Амплітуда A = {A}; частоти: F0={F[0]:.2f}, F1={F[1]:.2f}, F2={F[2]:.2f} Гц")

    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_3_1", floatfmt=".3g")

    lost = df[df["ВПШ"] <= 1.0]
    koef_lost = int(lost["koef_noise"].iloc[0]) if len(lost) else None
    print(f"Перший рівень, де піки губляться у шумі: koef_noise = {koef_lost}")

    plot_case(*spectra[15][:5], spectra[15][5], 15, spectra[15][6], IMG / "3_1_koef_15.png")
    plot_case(*spectra[60][:5], spectra[60][5], 60, spectra[60][6], IMG / "3_1_koef_60.png")
    if koef_lost:
        s = spectra[koef_lost]
        plot_case(*s[:5], s[5], koef_lost, s[6], IMG / "3_1_koef_lost.png")

    # Галерея спектрів для всіх koef_noise із завдання
    fig, axes = plt.subplots(5, 2, figsize=(11, 11), sharex=True)
    for ax, koef in zip(axes.T.ravel(), grid):
        t, y, y_noise, f, sp, F, ratio = spectra[koef]
        band = (f >= 200) & (f <= 460)
        ax.plot(f[band], sp[band], color=dm.C_VIOLET, lw=0.8)
        ax.set_title(f"koef_noise = {koef}, ВПШ = {ratio:.2f}", fontsize=9.5)
        ax.tick_params(labelsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel("f, Гц")
    fig.suptitle("Амплітудні спектри у смузі 200…460 Гц", fontweight="bold")
    dm.save_fig(fig, IMG / "3_1_spectra_gallery.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["koef_noise"], df["ВПШ"], "o-", color=dm.C_BLUE, label="Відношення пік/шум")
    ax.axhline(1.0, color=dm.C_RED, lw=1.2, ls="--", label="Межа видимості (ВПШ = 1)")
    ax.axvspan(15, 60, color=dm.C_BLUE, alpha=0.06, label="Діапазон завдання 15…60")
    ax.set_xlabel("koef_noise")
    ax.set_ylabel("ВПШ")
    ax.set_title("Видимість прихованих періодичностей у спектрі")
    ax.legend()
    dm.save_fig(fig, IMG / "3_1_peak_to_noise.png")
