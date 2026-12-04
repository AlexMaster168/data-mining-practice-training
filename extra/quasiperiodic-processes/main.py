"""
Відтворення та чисельна перевірка статті М. Одегов, М. Гаджиєв, Л. Глазунова, Л. Буката, М. Кочеткова
«Методика структурної ідентифікації моделей нестаціонарних квазіперіодичних процесів».

Модель (2): S(t) = Y(t) + Σ_k H_k(t) + ξ(t),  H_k(t) = (h_k + Δh_k(t)) · cos(Θ_k(t) + ξ_Θ,k(t)).
Імітаційна модель (9) і табл. 1:
  Y(t) = (1 + q)^{t/T},  T = 1095 діб (3 роки), q = 1;
  H_k(t) = (h_k + Δh_k·t/T) · cos(2π·t/T_k + Θ_k + ΔΘ_k·π·ξ_tr(t)),  k = 1, 2, 3;
  h = (0.25; 0.125; 0.01), Δh = (0.15; 0.25; 0), Θ = (0; 0.5π; 0), T_k = (365; 182.5; 7) діб;
  спотворена модель: ΔΘ = (0.125; 0; 0.01) — фазовий шум (трикутний розподіл ξ_tr на ±1),
                     A_ξ = 0.15 — адитивний рівномірний шум ±A_ξ.

Експерименти:
  E1  рис. 4–5: компоненти еталонної моделі та спотворений процес
  E2  формули (6)–(8): норми похідних тренду і гармонік — диференціювання пригнічує тренд і підсилює КПК
  E3  рис. 6–7, формула (10), табл. 2: показник модальності тижневого піка в спектрі процесу і його 2-ї похідної
  E4  крок 3–6 алгоритму і рис. 8: ФНЧ з частотою зрізу на 10% вище тижневої, оцінка КПК і тренду
  E5  обмеження методики: щонайменше 3 цикли за час спостережень і ≥ 8 відліків на період
  E6  крок 5 на синтетичному «трафіку» з прихованими циклами 28 і 40 днів (реальні дані IX.br / BCIX у статті
      наведені лише графіками, тому замінені моделлю з тими самими циклами)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
IMG, RES = HERE / "images", HERE / "results"
IMG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647", "#008a17"
GREY, INK = "#b4b4b4", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7",
                     "figure.dpi": 110, "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11})
LOG = []
T = 1095
TK = np.array([365.0, 182.5, 7.0])
H0, DH, TH0 = np.array([0.25, 0.125, 0.01]), np.array([0.15, 0.25, 0.0]), np.array([0, 0.5 * np.pi, 0])
WEEK = T / 7  # = 156.4 циклу за 3 роки (у статті «приблизно 160»)


def out(s=""):
    print(s, flush=True)
    LOG.append(str(s))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight")
    plt.close(fig)


def table(df, name, fmt=".4g"):
    df.to_csv(RES / f"{name}.csv", index=False, encoding="utf-8-sig")
    cols = [str(c).replace("|", r"\|") for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, fmt) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    (RES / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")


def model(rng, distorted=True, A_xi=0.15, h3=0.01, dtheta=(0.125, 0.0, 0.01)):
    t = np.arange(T, dtype=float)
    trend = 2.0 ** (t / T)                                   # (1 + q)^{t/T}, q = 1
    h0 = H0.copy()
    h0[2] = h3
    dth = np.array(dtheta) if distorted else np.zeros(3)
    comps = []
    for k in range(3):
        # ξ_tr — трикутний розподіл на ±1 як півсума двох рівномірних
        xi_tr = (rng.uniform(-1, 1, T) + rng.uniform(-1, 1, T)) / 2 if distorted else np.zeros(T)
        phase_noise = dth[k] * np.pi * xi_tr
        comps.append((h0[k] + DH[k] * t / T) * np.cos(2 * np.pi * t / TK[k] + TH0[k] + phase_noise))
    comps = np.array(comps)
    noise = rng.uniform(-A_xi, A_xi, T) if distorted else np.zeros(T)
    return t, trend, comps, trend + comps.sum(0) + noise


def deriv(x, n=1):
    for _ in range(n):
        x = np.diff(x)
    return x


def spectrum(x):
    """Амплітудний спектр; частота — у циклах за період спостережень."""
    sp = np.abs(np.fft.rfft(x - x.mean())) / len(x)
    return np.arange(len(sp)) * T / len(x), sp


def modality(x, f0=WEEK, narrow=2, wide=20):
    """Формула (10): середнє спектра в околі ±2 циклів від тижневого піку / середнє в околі ±20 циклів."""
    f, sp = spectrum(x)
    c = int(round(f0))
    return sp[c - narrow:c + narrow + 1].mean() / sp[c - wide:c + wide + 1].mean()


# =====================================================================================
def e1_model():
    out("\n=== E1. Еталонна та спотворена моделі (рис. 4–5) ===")
    rng = np.random.default_rng(0)
    t, trend, comps, S = model(rng)
    _, _, comps0, S0 = model(rng, distorted=False)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    a1.plot(t, trend, color=INK, label="тренд Y(t)")
    for k, c in zip(range(3), (BLUE, ORANGE, AQUA)):
        a1.plot(t, comps0[k], color=c, lw=1, label=f"КПК {k + 1}: T = {TK[k]:g} діб")
    a1.set_title("Еталонна модель: тренд і квазіперіодичні компоненти")
    a1.legend(fontsize=8, ncol=2)
    a2.plot(t, S, color=VIOLET, lw=0.7, label="спотворена модель S(t)")
    a2.plot(t, S0, color=INK, lw=1, alpha=0.6, label="еталон без шумів")
    a2.set_title("Спотворена модель (фазовий + адитивний шум)")
    a2.set_xlabel("t, доби")
    a2.legend(fontsize=8)
    save(fig, "e1_fig4_model.png")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    m = 61
    a1.plot(t[:m], comps0.sum(0)[:m], "o-", ms=3, color=BLUE)
    a1.set_title("КПК еталонної моделі, перші 2 місяці: тижневий цикл видно")
    a2.plot(t[:m], S[:m] - trend[:m], "o-", ms=3, color=VIOLET)
    a2.set_title("Спотворена модель мінус тренд, перші 2 місяці: тижневий цикл на око не видно")
    a2.set_xlabel("t, доби")
    save(fig, "e1_fig5_two_months.png")
    out(f"Розмах адитивного шуму ±0.15 у {0.15 / 0.01:.0f} разів більший за амплітуду тижневої КПК 0.01")


# =====================================================================================
def e2_derivative_norms():
    out("\n=== E2. Норми похідних (6)–(8): диференціювання пригнічує тренд і підсилює гармоніки ===")
    Tm = 4.0                                     # 4 роки (одиниця часу — рік)
    t = np.linspace(0, Tm, 20001)
    dt = t[1] - t[0]
    y0, y1, y2, h = 1.0, 0.5, 0.2, 0.1
    w1, w2 = 2 * np.pi * 4 / Tm, 2 * np.pi * 8 / Tm  # 4 і 8 циклів за 4 роки: річний і піврічний
    parts = {"тренд y0 + y1·t + y2·t²": y0 + y1 * t + y2 * t ** 2, "H1: річний цикл": h * np.cos(w1 * t),
             "H2: піврічний цикл": h * np.cos(w2 * t + 0.3)}
    rows = []
    for name, x in parts.items():
        d2 = np.gradient(np.gradient(x, dt), dt)
        d4 = np.gradient(np.gradient(d2, dt), dt)
        cut = slice(200, -200)  # без крайових ефектів чисельного диференціювання
        rows.append({"компонента": name, "‖x‖_m": np.abs(x).max(), "‖x''‖_m (чисельно)": np.abs(d2[cut]).max(),
                     "‖x⁗‖_m (чисельно)": np.abs(d4[cut]).max()})
    rows[0]["‖x''‖_m теорія"], rows[0]["‖x⁗‖_m теорія"] = 2 * y2, 0.0
    rows[1]["‖x''‖_m теорія"], rows[1]["‖x⁗‖_m теорія"] = h * w1 ** 2, h * w1 ** 4
    rows[2]["‖x''‖_m теорія"], rows[2]["‖x⁗‖_m теорія"] = h * w2 ** 2, h * w2 ** 4
    df = pd.DataFrame(rows)
    table(df, "e2_derivative_norms", ".4g")
    out(df.to_string(index=False))
    out(f"Відношення норм H2/H1: 2-а похідна {(w2 / w1) ** 2:.0f}×, 4-а похідна {(w2 / w1) ** 4:.0f}× "
        "(як у (8): у 4 і 16 разів)")


# =====================================================================================
def e3_modality(n_runs=200):
    out("\n=== E3. Показник модальності (10), табл. 2 ===")
    rng = np.random.default_rng(1)
    _, _, _, S = model(rng)
    f, sp = spectrum(S)
    f2, sp2 = spectrum(deriv(S, 2))
    band = (f > WEEK - 25) & (f < WEEK + 25)
    band2 = (f2 > WEEK - 25) & (f2 < WEEK + 25)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(f[band], sp[band], color=VIOLET)
    a2.plot(f2[band2], sp2[band2], color=BLUE)
    for a in (a1, a2):
        a.axvline(WEEK, color=RED, ls=":", lw=1.2)
    a1.set_title("Спектр спотвореної моделі F[S] біля тижневого циклу")
    a2.set_title("Спектр другої похідної F[S''] — тижневий пік виразніший")
    a2.set_xlabel(f"частота, циклів за 3 роки (тижневий цикл = {WEEK:.1f})")
    save(fig, "e3_fig6_spectra.png")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for _ in range(20):
        _, _, _, S = model(rng)
        f, sp = spectrum(S)
        f2, sp2 = spectrum(deriv(S, 2))
        a1.plot(f[band], sp[band] / sp[band].max(), color=VIOLET, lw=0.6, alpha=0.5)
        b2 = (f2 > WEEK - 25) & (f2 < WEEK + 25)
        a2.plot(f2[b2], sp2[b2] / sp2[b2].max(), color=BLUE, lw=0.6, alpha=0.5)
    for a in (a1, a2):
        a.axvline(WEEK, color=RED, ls=":", lw=1.2)
    a1.set_title("20 реалізацій: спектр процесу (нормовано)")
    a2.set_title("20 реалізацій: спектр другої похідної (нормовано)")
    a2.set_xlabel("частота, циклів за 3 роки")
    save(fig, "e3_fig7_20_runs.png")

    article = {10: (2.46, 5.75), 15: (2.02, 4.23), 20: (1.78, 3.42)}
    rows = []
    for ratio, (a_s, a_d) in article.items():
        A_xi = ratio * 0.01
        m0, m2, m4, det0, det2, g0, g2 = [], [], [], 0, 0, [], []
        for _ in range(n_runs):
            _, _, _, S = model(rng, A_xi=A_xi)
            m0.append(modality(S))
            m2.append(modality(deriv(S, 2)))
            m4.append(modality(deriv(S, 4)))
            for x, store in ((S, g0), (deriv(S, 2), g2)):   # глобальна домінантність: пік тижня / максимум спектра
                f, sp = spectrum(x)
                c = int(round(WEEK * len(x) / T))
                store.append(sp[c - 2:c + 3].max() / sp[2:].max())
            for x, which in ((S, 0), (deriv(S, 2), 2)):
                f, sp = spectrum(x)
                w = (f > WEEK - 20) & (f < WEEK + 20)
                hit = abs(f[w][np.argmax(sp[w])] - WEEK) < 1.5
                det0 += hit and which == 0
                det2 += hit and which == 2
        rows.append({"A_ξ / h₃": ratio, "η для S (модель)": np.mean(m0), "η для S (стаття)": a_s,
                     "η для S'' (модель)": np.mean(m2), "η для S'' (стаття)": a_d, "η для S⁗ (модель)": np.mean(m4),
                     "пік тижня — максимум у ±20 (S)": det0 / n_runs, "пік тижня — максимум у ±20 (S'')": det2 / n_runs,
                     "пік тижня / max усього спектра (S)": np.mean(g0),
                     "пік тижня / max усього спектра (S'')": np.mean(g2)})
    df = pd.DataFrame(rows)
    table(df, "e3_table2_modality", ".3g")
    out(df.to_string(index=False))


# =====================================================================================
def lpf(x, f_cut):
    sp = np.fft.rfft(x)
    f = np.arange(len(sp)) * T / len(x)
    sp[f > f_cut] = 0
    return np.fft.irfft(sp, n=len(x))


def e4_filtering():
    out("\n=== E4. Кроки 3–6: ФНЧ, оцінки КПК і тренду (рис. 8) ===")
    rng = np.random.default_rng(2)
    t, trend, comps, S = model(rng)
    _, _, comps0, S0 = model(rng, distorted=False)
    f_cut = 1.1 * WEEK                                  # на 10% вище тижневого циклу
    Sf = lpf(S, f_cut)
    noise_in = np.var(S - S0)
    noise_out = np.var(Sf - S0)
    out(f"Частота зрізу ФНЧ {f_cut:.1f} циклів/3 роки; дисперсія відхилення від еталону: {noise_in:.5f} → {noise_out:.5f} "
        f"(зменшення у {noise_in / noise_out:.1f} разів; у статті — приблизно у 30)")
    frac = f_cut / (T / 2)
    out(f"Теоретична межа для білого шуму: ФНЧ пропускає {frac:.1%} смуги, тобто дисперсія зменшується не більш ніж у "
        f"{1 / frac:.1f} разів — 30-кратне зменшення при збереженні тижневого циклу неможливе")
    trend_est = lpf(Sf, 2.5)                             # тренд: нижче мінімально допустимих 3 циклів
    kpk_est = Sf - trend_est
    rows = [{"оцінка": "тренд", "СКВ відхилення від еталону": np.std(trend_est - trend),
             "відносне, % від розмаху": np.std(trend_est - trend) / np.ptp(trend) * 100},
            {"оцінка": "сума КПК", "СКВ відхилення від еталону": np.std(kpk_est - comps0.sum(0)),
             "відносне, % від розмаху": np.std(kpk_est - comps0.sum(0)) / np.ptp(comps0.sum(0)) * 100}]
    table(pd.DataFrame(rows), "e4_estimates", ".4g")
    out(pd.DataFrame(rows).to_string(index=False))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    a1.plot(t, S, color=GREY, lw=0.6, label="спотворена модель")
    a1.plot(t, Sf, color=BLUE, lw=1, label=f"після ФНЧ (зріз {f_cut:.0f} циклів)")
    a1.plot(t, trend_est, color=ORANGE, lw=2, label="оцінка тренду")
    a1.plot(t, trend, color=INK, ls="--", lw=1, label="справжній тренд")
    a1.legend(fontsize=8)
    a1.set_title("Спотворена модель до і після фільтрації ФНЧ")
    a2.plot(t[:120], kpk_est[:120], color=BLUE, label="оцінка КПК")
    a2.plot(t[:120], comps0.sum(0)[:120], color=INK, ls="--", lw=1, label="еталонні КПК")
    a2.set_title("Перші 4 місяці: тижневий цикл у відфільтрованій оцінці відновлено")
    a2.set_xlabel("t, доби")
    a2.legend(fontsize=8)
    save(fig, "e4_fig8_filtering.png")


# =====================================================================================
def e5_limits():
    out("\n=== E5. Обмеження методики ===")
    rng = np.random.default_rng(3)
    N = 1095
    t = np.arange(N, dtype=float)
    rows = []
    # (а) нижня межа: КПК з k циклами за спостереження проти залишку експоненційного тренду після 2-ї похідної
    for cycles in (1, 2, 3, 4, 5, 6, 8):
        hits = 0
        for _ in range(200):
            trend = 2 ** (t / N + rng.uniform(-0.2, 0.2))                       # тренд, як у моделі (9)
            x = trend + 0.03 * np.cos(2 * np.pi * cycles * t / N + rng.uniform(0, 2 * np.pi)) + rng.normal(0, 0.002, N)
            f, sp = spectrum(deriv(x, 2))
            hits += abs(f[1 + np.argmax(sp[1:12])] - cycles) < 0.75
        rows.append({"перевірка": "циклів КПК за спостереження", "значення": cycles, "виявлено, %": hits / 2})
    # (б) верхня межа: часове «тремтіння» відліків σ = 0.5 відліку гасить амплітуду коротких періодів
    sig = 0.5
    N2 = 1680                                   # ділиться на всі періоди — без розтікання спектра
    t2 = np.arange(N2, dtype=float)
    for spp in (2.5, 3, 4, 6, 8, 12, 16):
        amps = []
        for _ in range(100):
            tj = t2 + rng.normal(0, sig, N2)                                       # моменти відліків із джитером
            x = np.cos(2 * np.pi * tj / spp)
            sp = np.abs(np.fft.rfft(x)) / N2
            amps.append(sp[int(round(N2 / spp))] * 2)
        rows.append({"перевірка": "відліків на період (джитер 0.5 відліку)", "значення": spp,
                     "збережена амплітуда, %": np.mean(amps) * 100,
                     "теорія exp(−(2πσ/P)²/2), %": np.exp(-0.5 * (2 * np.pi * sig / spp) ** 2) * 100})
    df = pd.DataFrame(rows)
    table(df, "e5_limits", ".3g")
    out(df.to_string(index=False))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    d1 = df[df["перевірка"] == "циклів КПК за спостереження"]
    d2 = df[df["перевірка"].str.startswith("відліків")]
    a1.plot(d1["значення"], d1["виявлено, %"], "o-", color=BLUE)
    a1.axvline(3, color=RED, ls=":", label="межа статті: 3 цикли")
    a1.set_xlabel("циклів КПК за час спостережень")
    a1.set_ylabel("правильне виявлення, %")
    a1.set_title("Нижня межа: відокремлення від тренду")
    a2.plot(d2["значення"], d2["збережена амплітуда, %"], "o-", color=ORANGE, label="моделювання")
    a2.plot(d2["значення"], d2["теорія exp(−(2πσ/P)²/2), %"], "--", color=INK, label="теорія")
    a2.axvline(8, color=RED, ls=":", label="межа статті: 8 відліків")
    a2.set_xlabel("відліків на період P")
    a2.set_ylabel("збережена амплітуда, %")
    a2.set_title("Верхня межа: джитер відліків σ = 0.5")
    for a in (a1, a2):
        a.legend(fontsize=8)
    save(fig, "e5_limits.png")


# =====================================================================================
def e6_traffic():
    out("\n=== E6. Синтетичний «трафік» (крок 5): річний, піврічний, тижневий, 28- і 40-денний цикли ===")
    rng = np.random.default_rng(4)
    t = np.arange(T, dtype=float)
    trend = 4 * 2 ** (t / T)
    cycles = {"рік": (365.25, 0.35), "півроку": (182.6, 0.20), "40 днів": (40.0, 0.06), "28 днів": (28.0, 0.07),
              "тиждень": (7.0, 0.25)}
    x = trend * (1 + sum(a * np.cos(2 * np.pi * t / p + rng.uniform(0, 6.3)) for p, a in cycles.values()))
    x += rng.normal(0, 0.6, T)
    d2 = deriv(x, 2)
    f_cut = 1.1 * T / 7
    sp = np.fft.rfft(d2)
    f = np.arange(len(sp)) * T / len(d2)
    sp[(f > f_cut) | (f < 4.5)] = 0                       # ФНЧ + ФВЧ (прибираємо залишки тренду)
    y = np.fft.irfft(sp, n=len(d2))
    F, A = spectrum(y)
    per_year = F * 365.25 / T
    A = A / A.max()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(per_year, A, color=BLUE)
    for name, (p, _) in cycles.items():
        ax.axvline(365.25 / p, color=RED, ls=":", lw=1)
        ax.text(365.25 / p, 1.02, name, rotation=90, ha="center", va="bottom", fontsize=8)
    ax.set_xlim(0, 60)
    ax.set_xlabel("частота, циклів на рік")
    ax.set_ylabel("амплітуда (відносно максимуму)")
    ax.set_title("Спектр 2-ї похідної після ФНЧ+ФВЧ: приховані цикли синтетичного трафіку")
    save(fig, "e6_traffic_spectrum.png")
    rows = []
    for name, (p, a) in cycles.items():
        fy = 365.25 / p
        w = (per_year > fy - 0.7) & (per_year < fy + 0.7)
        nb = (per_year > fy - 4) & (per_year < fy + 4) & ~w
        rows.append({"цикл": name, "циклів на рік": round(fy, 2), "амплітуда в моделі": a,
                     "пік / сусідній фон": A[w].max() / (A[nb].mean() + 1e-12)})
    df = pd.DataFrame(rows)
    table(df, "e6_traffic", ".3g")
    out(df.to_string(index=False))
    out("Піврічний і річний цикли (2 і 1 цикл на рік) після 2-ї похідної і ФВЧ пригнічені — 1 цикл/рік = 3 цикли "
        "за 3 роки, тобто саме на межі методики.")


if __name__ == "__main__":
    e1_model()
    e2_derivative_norms()
    e3_modality()
    e4_filtering()
    e5_limits()
    e6_traffic()
    (RES / "protocol.txt").write_text("\n".join(LOG), encoding="utf-8")
