"""
Завдання 3.4 (підвищеної складності) — додаткова режекторна фільтрація у просторі ДПФ
між частотами f0…f1 та f1…f2 (рис. 3.13) поверх ФНЧ+ФВЧ із Завдання 3.2.
Смуга режекції: (f_k + w, f_(k+1) − w), де w — напівширина «вікна» навколо гармоніки.
Досліджується вплив w та порівняння з результатом Завдання 3.2.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm
from signal_model import make_signal, deviation, SAMPLES_PER_SECOND

GN, SN = dm.GN, dm.SN
IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
FS = SAMPLES_PER_SECOND
KOEF_NOISE = 5
WINDOWS = [0.5, 1, 2, 3, 5, 10, 20]

if __name__ == "__main__":
    print("------------------\nЗавдання 3.4\n------------------")
    t, y, y_noise, A, F, noise_level = make_signal(GN, SN, KOEF_NOISE)
    f_hf = F[0] * 0.95
    f_lf = F[2] * 1.05  # оптимум ФНЧ із Завдання 3.2

    y_base = dm.fft_band_filter(y_noise, FS, f_low=f_hf, f_high=f_lf)
    s_base, d_base = deviation(y, y_base, y_noise)
    print(f"Без режекторів (3.2): σ = {s_base:.4e}, δy = {d_base:.4e}")

    rows = [{"w, Гц": "—", "смуги режекції, Гц": "немає (ФНЧ+ФВЧ, 3.2)", "σ[Δy]": s_base,
             "δy": d_base, "виграш, разів": 1.0}]
    results = {}
    for w in WINDOWS:
        notches = [(F[0] + w, F[1] - w), (F[1] + w, F[2] - w)]
        y_est = dm.fft_band_filter(y_noise, FS, f_low=f_hf, f_high=f_lf, notches=notches)
        s, d = deviation(y, y_est, y_noise)
        results[w] = (y_est, notches, s)
        rows.append({"w, Гц": w,
                     "смуги режекції, Гц": "; ".join(f"{a:.1f}–{b:.1f}" for a, b in notches),
                     "σ[Δy]": s, "δy": d, "виграш, разів": s_base / s})
        print(f"w = {w:>4} Гц: σ = {s:.4e}, δy = {d:.4e}, виграш {s_base / s:.2f}×")
    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_3_4")

    w_best = min(results, key=lambda k: results[k][2])
    y_best, notches, _ = results[w_best]
    f = np.fft.rfftfreq(len(y), 1 / FS)
    band = (f >= 230) & (f <= 430)
    s_in = np.abs(np.fft.rfft(y_noise)) / len(y)
    s_out = np.abs(np.fft.rfft(y_best)) / len(y)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    ax1.plot(f[band], s_in[band], color=dm.C_NOISE, lw=0.9, label="|S(f)| сигнал + шум")
    ax1.plot(f[band], s_out[band], color=dm.C_VIOLET, lw=1.2, label="|S(f)| після фільтрації")
    for a, b in notches:
        ax1.axvspan(a, b, color=dm.C_RED, alpha=0.10)
    ax1.axvspan(0, 0, color=dm.C_RED, alpha=0.10, label=f"Режекторні смуги (w = {w_best} Гц)")
    ax1.set_xlim(230, 430)
    ax1.set_xlabel("f, Гц")
    ax1.set_title("Спектр: ФНЧ + ФВЧ + режекторні фільтри")
    ax1.legend(loc="upper right")
    n = int(0.03 * FS)
    ax2.plot(t[:n], y[:n], color=dm.C_BLUE, lw=1.8, label="Сигнал без шуму")
    ax2.plot(t[:n], y_base[:n], color=dm.C_YELLOW, lw=1, label="ФНЧ+ФВЧ (3.2)")
    ax2.plot(t[:n], y_best[:n], color=dm.C_ORANGE, lw=1.2, ls="--", label="ФНЧ+ФВЧ+режектори (3.4)")
    ax2.set_xlabel("t, с")
    ax2.set_ylabel("y(t)")
    ax2.legend(loc="upper right")
    dm.save_fig(fig, IMG / "3_4_notch_best.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogx(WINDOWS, [results[w][2] for w in WINDOWS], "o-", color=dm.C_ORANGE,
                label="З режекторами (3.4)")
    ax.axhline(s_base, color=dm.C_BLUE, ls="--", label="Тільки ФНЧ+ФВЧ (3.2)")
    ax.set_xlabel("Напівширина вікна навколо гармоніки w, Гц")
    ax.set_ylabel("σ[Δy]")
    ax.set_title("Ефект режекторної фільтрації")
    ax.legend()
    dm.save_fig(fig, IMG / "3_4_window_effect.png")
