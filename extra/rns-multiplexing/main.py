"""
Відтворення та чисельна перевірка статті «Мультиплексний спосіб передавання даних в системах
залишкових класів» (Багачук, Гаджиєв, Назаренко, Одегов, Степанов).

Експерименти:
  E1  кодування / декодування СЗК (CRT) для RNS = [2,3,5,7] і [3,4,11,13,23]
  E2  принцип незалежності мультиплексування: відмова каналу одного модуля
  E3  дешифратор ККЗ по модулю 3 (табл. 2) — правильна таблиця істинності та звірка зі статтею
  E4  інформаційна надлишковість логічно залежних (one-hot) каналів
  E5  рис. 1 — парадокс логічно залежних каналів (інтервал Найквіста)
  E6  рис. 2 — стійкість до дисперсії + моделювання Монте-Карло
  E7  рис. 3 — поляризаційне та просторове мультиплексування
  E8  рис. 4 — міжсимвольна інтерференція і захисний інтервал + Монте-Карло
  E9  формули (5)-(9): швидкість для табл. 3, правило розміщення модулів
  E10 подальша робота зі статті: алфавіти СЗК з ємністю, близькою до 2^n
"""
import sys
from itertools import combinations, product
from math import log2, prod
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, Circle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rns  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
IMG, RES = HERE / "images", HERE / "results"
IMG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
GREY, INK = "#b4b4b4", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "figure.dpi": 110, "legend.frameon": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
RNG = np.random.default_rng(2024)
LOG = []


def out(s=""):
    print(s)
    LOG.append(str(s))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight")
    plt.close(fig)


def table(df, name):
    df.to_csv(RES / f"{name}.csv", index=False, encoding="utf-8-sig")
    cols = [str(c).replace("|", r"\|") for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in row) + " |")
    (RES / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")


# =====================================================================================
def e1_encode_decode():
    out("\n=== E1. Кодування / декодування СЗК ===")
    rows = []
    for moduli in ([2, 3, 5, 7], [3, 4, 11, 13, 23]):
        rns.check_moduli(moduli)
        V = rns.capacity(moduli)
        ok = all(rns.decode(rns.encode(k, moduli), moduli) == k for k in range(V))
        codes = {tuple(rns.encode(k, moduli)) for k in range(V)}
        rows.append({"RNS": str(moduli), "V(RNS)": V, "I = log2 V, біт": round(log2(V), 3),
                     "унікальних кодів": len(codes), "CRT відновлює всі символи": "так" if ok else "НІ"})
        out(f"{moduli}: V = {V}, log2 V = {log2(V):.3f} біт, взаємно однозначно: {ok and len(codes) == V}")
    table(pd.DataFrame(rows), "e1_capacity")

    moduli = [2, 3, 5, 7]
    sample = pd.DataFrame([{"k": k, **{f"mod {m}": r for m, r in zip(moduli, rns.encode(k, moduli))},
                            "decode": rns.decode(rns.encode(k, moduli), moduli)} for k in (0, 1, 2, 17, 101, 209)])
    table(sample, "e1_examples")

    k = np.arange(rns.capacity(moduli))
    R = np.array([[kk % m for kk in k] for m in moduli])
    fig, ax = plt.subplots(figsize=(12, 2.6))
    im = ax.imshow(R / (np.array(moduli)[:, None] - 1), aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_yticks(range(len(moduli)), [f"mod {m}" for m in moduli])
    ax.set_xlabel("номер символу k (0…209)")
    ax.set_title("Код СЗК: залишки символів алфавіту RNS = [2, 3, 5, 7] (колір — залишок / (M−1))")
    ax.grid(False)
    fig.colorbar(im, ax=ax, pad=0.01)
    save(fig, "e1_residue_map.png")


# =====================================================================================
def e2_fault_tolerance():
    out("\n=== E2. Принцип незалежності мультиплексування: відмова ККЗ одного модуля ===")
    kinds = {2: "поляризаційний (2 осі)", 3: "просторовий (3 волокна)", 5: "часовий (5 слотів)", 7: "частотний (7 несучих)"}
    moduli = [2, 3, 5, 7]
    V = rns.capacity(moduli)
    rows = []
    for m in moduli:
        rest = [x for x in moduli if x != m]
        Vr = rns.capacity(rest)
        rows.append({"відмова ККЗ": f"mod {m}: {kinds[m]}", "V до": V, "V після": Vr,
                     "алфавіт менший у, разів": V // Vr,
                     "біт/символ до": round(log2(V), 3), "біт/символ після": round(log2(Vr), 3),
                     "втрата швидкості в бітах, %": round(100 * (1 - log2(Vr) / log2(V)), 1)})
    df = pd.DataFrame(rows)
    table(df, "e2_fault_tolerance")
    out(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(moduli))
    ax.bar(x - 0.2, 100 / df["алфавіт менший у, разів"], width=0.38, color=GREY, label="ємність алфавіту, % від початкової")
    ax.bar(x + 0.2, 100 - df["втрата швидкості в бітах, %"], width=0.38, color=BLUE,
           label="швидкість у бітах, % від початкової")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f"відмова mod {m}" for m in moduli])
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title("Що лишається після відмови ККЗ одного модуля (RNS = [2,3,5,7])")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(100 - df["втрата швидкості в бітах, %"]):
        ax.text(i + 0.2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5)
    save(fig, "e2_fault_tolerance.png")


# =====================================================================================
def e3_decoder_mod3():
    out("\n=== E3. Дешифратор станів ККЗ по модулю 3 (табл. 2) ===")
    # Табл. 2 статті: (канал2, канал1, канал0) -> (B1, B0, Error)
    article = {(0, 0, 0): (0, 0, 1), (0, 0, 1): (0, 0, 0), (0, 1, 0): (1, 0, 0), (0, 1, 1): (1, 1, 1),
               (1, 0, 0): (1, 1, 0), (1, 0, 1): (1, 1, 1), (1, 1, 0): (1, 1, 1), (1, 1, 1): (1, 1, 1)}
    rows = []
    for c2, c1, c0 in product((0, 1), repeat=3):
        r, err = rns.decode_kkz([c0, c1, c2])  # індекс підканалу = значення залишку
        b1, b0 = ((r >> 1) & 1, r & 1) if r is not None else (1, 1)
        a = article[(c2, c1, c0)]
        ok = (b1, b0, err) == a if not err else err == a[2]
        rows.append({"канал 2": c2, "канал 1": c1, "канал 0": c0, "залишок": "—" if r is None else r,
                     "B1 B0 Error (модель)": f"{b1} {b0} {err}", "B1 B0 Error (стаття)": " ".join(map(str, a)),
                     "збіг": "так" if ok else "**ні**"})
    df = pd.DataFrame(rows)
    table(df, "e3_decoder_mod3")
    out(df.to_string(index=False))
    bad = df[df["збіг"] != "так"]
    out(f"Розбіжностей зі статтею: {len(bad)}")


# =====================================================================================
def e4_redundancy():
    out("\n=== E4. Інформаційна надлишковість логічно залежних каналів ===")
    M = np.arange(2, 33)
    dep, ind = np.log2(M), M.astype(float)
    df = pd.DataFrame({"M": [2, 3, 5, 7, 11, 13, 23], })
    df["біт (логічно залежні, M станів)"] = np.log2(df["M"]).round(3)
    df["біт (незалежні, 2^M станів)"] = df["M"]
    df["ефективність log2(M)/M"] = (np.log2(df["M"]) / df["M"]).round(3)
    table(df, "e4_redundancy")
    out(df.to_string(index=False))
    out("Приклад статті: mod 7 — 2^7 = 128 станів у незалежних каналах проти 7 у логічно залежних.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(M, dep / ind * 100, "o-", color=BLUE, ms=4)
    for m in (2, 3, 5, 7, 11, 13, 23):
        ax.annotate(f"M={m}", (m, np.log2(m) / m * 100), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("модуль M (кількість фізичних підканалів ККЗ)")
    ax.set_ylabel("log2(M) / M, %")
    ax.set_title("Скільки інформації переносить ККЗ відносно незалежних каналів")
    save(fig, "e4_redundancy.png")


# =====================================================================================
def e5_figure1():
    out("\n=== E5. Рис. 1 — парадокс логічно залежних та незалежних каналів ===")
    t = np.linspace(-30, 30, 3000)
    T, t1 = 10.0, 2.0
    sig = rns.sigma_for_width(T) * 0.55
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    code = [1, 1, 0, 1, 1]
    for i, c in enumerate(code):
        t0 = (i - 2) * T
        a1.plot(t, rns.gauss(t, t0, sig, 1.0 if c else 0.25), color=BLUE if c else ORANGE, lw=1.6)
    a1.set_title("Логічно незалежні канали: посилка 1,1,0,1,1, інтервал Найквіста T = 10 пс")
    a1.plot([], [], color=BLUE, label="«1» — високий рівень")
    a1.plot([], [], color=ORANGE, label="«0» — низький рівень (вище порогу шуму)")
    a1.legend(loc="upper right", fontsize=8)
    centers = np.arange(-24, 25, t1)
    active = 12
    for i, t0 in enumerate(centers):
        a2.plot(t, rns.gauss(t, t0, sig, 1.0), color=GREY, lw=0.8, ls="--")
    a2.plot(t, rns.gauss(t, centers[active], sig, 1.0), color=RED, lw=2, label="єдиний активний субтакт")
    a2.set_title(f"Логічно залежні канали: 25 субтактів t1 = {t1:.0f} пс, активний лише один")
    a2.legend(loc="upper right", fontsize=8)
    for a in (a1, a2):
        a.set_ylabel("амплітуда")
    a2.set_xlabel("t, пс")
    save(fig, "e5_fig1_nyquist_paradox.png")
    out(f"25 субтактів по {t1} пс у 50 пс: імпульси перекриваються, але міжімпульсної інтерференції немає — "
        "одночасно активний лише один.")


# =====================================================================================
def simulate_dispersion(broadening, n_trials=4000, noise=0.08):
    """5 часових слотів по T = 10 пс. Імпульс розширюється у b разів (енергія зберігається: амплітуда 1/√b).
    OOK: 5 незалежних біт, рівні 1 і 0.25, поріг посередині. One-hot: активний 1 слот із 5, рішення argmax."""
    T, n = 10.0, 5
    centers = (np.arange(n) - 2) * T
    s0 = rns.sigma_for_width(T) * 0.55
    s = s0 * broadening
    amp = 1 / np.sqrt(broadening)
    # матриця впливу імпульсу слота j на відлік у центрі слота i
    H = amp * np.exp(-0.5 * ((centers[:, None] - centers[None, :]) / s) ** 2)
    # OOK
    bits = RNG.integers(0, 2, size=(n_trials, n))
    levels = np.where(bits == 1, 1.0, 0.25)
    y = levels @ H.T + RNG.normal(0, noise, size=(n_trials, n))
    thr = amp * (1.0 + 0.25) / 2
    ber = np.mean((y > thr).astype(int) != bits)
    # one-hot
    sym = RNG.integers(0, n, size=n_trials)
    y2 = H[:, sym].T + RNG.normal(0, noise, size=(n_trials, n))
    ser = np.mean(np.argmax(y2, axis=1) != sym)
    return ber, ser


def e6_figure2():
    out("\n=== E6. Рис. 2 — стійкість до дисперсійних ефектів ===")
    t = np.linspace(-30, 30, 3000)
    T = 10.0
    s = rns.sigma_for_width(T) * 0.55 * 3.2
    centers = (np.arange(5) - 2) * T
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    lv = [1, 1, 0.25, 1, 1]
    total = sum(rns.gauss(t, c, s, a) for c, a in zip(centers, lv))
    for c, a in zip(centers, lv):
        a1.plot(t, rns.gauss(t, c, s, a), color=GREY, ls="--", lw=0.9)
    a1.plot(t, total, color=RED, lw=2, label="огинаюча на прийомі")
    a1.set_title("Логічно незалежні канали після дисперсії: імпульси зливаються")
    a1.legend(loc="upper right", fontsize=8)
    for c in centers:
        a2.plot(t, rns.gauss(t, c, s, 1.0), color=GREY, ls="--", lw=0.9)
    a2.plot(t, rns.gauss(t, centers[2], s, 1.0), color=RED, lw=2, label="активний (єдиний) імпульс")
    a2.set_title("Логічно залежні канали: позиція єдиного імпульсу визначається впевнено")
    a2.legend(loc="upper right", fontsize=8)
    a2.set_xlabel("t, пс")
    for a in (a1, a2):
        a.set_ylabel("амплітуда")
    save(fig, "e6_fig2_dispersion.png")

    bs = np.round(np.arange(1.0, 6.01, 0.25), 2)
    res = [simulate_dispersion(b) for b in bs]
    df = pd.DataFrame({"розширення імпульсу b": bs, "BER OOK (незалежні)": [r[0] for r in res],
                       "SER one-hot (залежні)": [r[1] for r in res]})
    table(df[df["розширення імпульсу b"].isin([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])], "e6_dispersion_mc")
    out(df[df["розширення імпульсу b"].isin([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])].to_string(index=False))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(bs, df.iloc[:, 1], "o-", color=ORANGE, ms=4, label="OOK, 5 незалежних біт (5 біт / 50 пс)")
    ax.plot(bs, df.iloc[:, 2], "s-", color=BLUE, ms=4, label="one-hot ККЗ, 1 із 5 (2.32 біт / 50 пс)")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("коефіцієнт дисперсійного розширення імпульсу b")
    ax.set_ylabel("ймовірність помилки")
    ax.set_title("Монте-Карло: стійкість до дисперсії (шум σ = 0.08)")
    ax.legend(fontsize=8.5)
    save(fig, "e6_dispersion_mc.png")


# =====================================================================================
def e7_figure3():
    out("\n=== E7. Рис. 3 — поляризаційне та просторове мультиплексування ===")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    ax = axes[0]
    ax.add_patch(Circle((0, 0), 1.05, color=YELLOW, alpha=0.25))
    for ang, c in zip((0, 60, 120), (BLUE, ORANGE, AQUA)):
        ax.add_patch(Ellipse((0, 0), 2.0, 0.45, angle=ang, fc=c, alpha=0.25, ec=c, lw=1.5))
    ax.set_title("3 поляризаційних канали, крок 60°")
    ax2 = axes[1]
    ax2.add_patch(Circle((0, 0), 1.05, color=YELLOW, alpha=0.25))
    for ang, c in zip(range(0, 180, 30), [BLUE, ORANGE, AQUA, VIOLET, RED, YELLOW]):
        ax2.add_patch(Ellipse((0, 0), 2.0, 0.12, angle=ang, fc="none", ec=c, lw=1.6))
    ax2.set_title("Логічна залежність: 6 осей, малий ексцентриситет")
    ax3 = axes[2]
    ax3.add_patch(Circle((0, 0), 1.0, fc="#f3f3f3", ec=BLUE, lw=1.5))
    for (x, y) in [(0, 0)] + [(0.45 * np.cos(a), 0.45 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)[:-1]] \
            + [(0.8 * np.cos(a), 0.8 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6]:
        ax3.add_patch(Circle((x, y), 0.07, fc="none", ec=RED, lw=1.3))
    ax3.set_title("Мікроструктуроване волокно: 13 осердь")
    for a in axes:
        a.set_xlim(-1.15, 1.15)
        a.set_ylim(-1.15, 1.15)
        a.set_aspect("equal")
        a.axis("off")
    save(fig, "e7_fig3_polarization_space.png")
    # Оцінка перекриття еліпсів (міжканальна інтерференція): частка площі, спільна для двох еліпсів
    xs = np.linspace(-1.1, 1.1, 801)
    X, Y = np.meshgrid(xs, xs)

    def inside(ang, a=1.0, b=0.225):
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        u, v = X * c + Y * s, -X * s + Y * c
        return (u / a) ** 2 + (v / b) ** 2 <= 1
    e0, e60 = inside(0), inside(60)
    out(f"Перекриття двох сусідніх еліпсів (60°): {np.sum(e0 & e60) / np.sum(e0) * 100:.1f}% площі еліпса — "
        "при одночасній передачі це інтерференція, при логічній залежності — неважливо.")


# =====================================================================================
def simulate_isi(sigma, guard_slots, n_symbols=6000, Mt=5, t1=2.0, noise=0.08):
    """Послідовність символів, у кожному активний 1 із Mt субтактів по t1 пс; між символами — захисний
    інтервал guard_slots·t1. Рішення: argmax по відліках у центрах субтактів символу."""
    period = Mt + guard_slots
    sym = RNG.integers(0, Mt, size=n_symbols)
    pos = np.arange(n_symbols) * period + sym          # позиції імпульсів у субтактах
    errors = 0
    # вплив сусідніх символів: лише сусідні ±1 мають помітний внесок
    for i in range(1, n_symbols - 1):
        slots = i * period + np.arange(Mt)
        y = np.zeros(Mt)
        for j in (i - 1, i, i + 1):
            y += np.exp(-0.5 * ((slots - pos[j]) * t1 / sigma) ** 2)
        y += RNG.normal(0, noise, Mt)
        errors += np.argmax(y) != sym[i]
    return errors / (n_symbols - 2)


def e8_figure4():
    out("\n=== E8. Рис. 4 — міжсимвольна інтерференція та захисний інтервал ===")
    t = np.linspace(2.5, 35, 2000)
    t1, Mt = 2.0, 5
    s = 1.0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for k in range(10):
        a1.plot(t, rns.gauss(t, 10.5 + k * t1, s), color=GREY, ls="--", lw=0.9)
    a1.plot(t, rns.gauss(t, 10.5 + 4 * t1, s), color=RED, lw=2)
    a1.plot(t, rns.gauss(t, 10.5 + 5 * t1, s), color=RED, lw=2)
    a1.set_title("Без захисного інтервалу: останній слот символу n і перший слот символу n+1 поруч")
    starts = [8.0, 8.0 + Mt * t1 + 5.0]
    for st in starts:
        for k in range(Mt):
            a2.plot(t, rns.gauss(t, st + k * t1, s), color=GREY, ls="--", lw=0.9)
    a2.plot(t, rns.gauss(t, starts[0] + 4 * t1, s), color=RED, lw=2)
    a2.plot(t, rns.gauss(t, starts[1], s), color=RED, lw=2)
    a2.axvspan(starts[0] + 4 * t1 + 1, starts[1] - 1, color=AQUA, alpha=0.12, label="захисний інтервал")
    a2.set_title("Із захисним інтервалом між кодовими посилками")
    a2.legend(loc="upper right", fontsize=8)
    a2.set_xlabel("t, пс")
    for a in (a1, a2):
        a.set_ylabel("амплітуда")
    save(fig, "e8_fig4_isi.png")

    sigmas = np.round(np.arange(0.6, 2.61, 0.2), 2)
    rows = []
    for sg in sigmas:
        rows.append({"σ імпульсу, пс": sg, "SER без захисту": simulate_isi(sg, 0),
                     "SER захист 2 субтакти": simulate_isi(sg, 2), "SER захист T = 5 субтактів": simulate_isi(sg, 5)})
    df = pd.DataFrame(rows)
    table(df, "e8_isi_mc")
    out(df.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for col, c, mk in zip(df.columns[1:], (RED, YELLOW, BLUE), "o^s"):
        ax.plot(df.iloc[:, 0], df[col], marker=mk, color=c, ms=4, label=col)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("ефективна півширина імпульсу σ, пс (t1 = 2 пс)")
    ax.set_ylabel("ймовірність помилки символу")
    ax.set_title("Монте-Карло: роль захисного інтервалу (Mt = 5)")
    ax.legend(fontsize=8.5)
    save(fig, "e8_isi_mc.png")


# =====================================================================================
def e9_formulas():
    out("\n=== E9. Формули (5)-(9) ===")
    W = 100e9
    T = 1 / W
    out(f"(5) B = W·T ≈ 1: W = 100 ГГц -> T = {T * 1e12:.0f} пс")
    out(f"(7) приклад табл. 1: Mt = 5, t1 = 2 пс, T = 10 пс -> k = 5, dT = {rns.guard_slowdown(5, 5):.2f}")
    moduli = [3, 4, 11, 13, 23]
    V = rns.capacity(moduli)
    info = log2(V)
    t1, Tg = 1e-12, 10e-12
    BR = rns.bit_rate(moduli, 23, t1, Tg)
    BRs = BR / (3 * 13)
    BRc = BRs / 1.33
    rows = [{"величина": "V(RNS)", "розрахунок": V, "стаття": 39468},
            {"величина": "I = log2 V, біт", "розрахунок": round(info, 3), "стаття": 15.27},
            {"величина": "BR, Тбіт/с (8)", "розрахунок": round(BR / 1e12, 4), "стаття": 0.4627},
            {"величина": "BR* = BR/(Mf·Mc), Гбіт/с (9)", "розрахунок": round(BRs / 1e9, 2), "стаття": 11.9},
            {"величина": "BR*/1.33 (захисні смуги), Гбіт/с", "розрахунок": round(BRc / 1e9, 2), "стаття": 8.95},
            {"величина": "відносно DWDM 10 Гбіт/с, %", "розрахунок": round(BRc / 10e9 * 100, 1), "стаття": "≈ 90"}]
    df = pd.DataFrame(rows)
    table(df, "e9_rates")
    out(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4))
    Mt = np.arange(2, 33)
    for k, c in zip((2, 5, 10), (AQUA, BLUE, ORANGE)):
        ax.plot(Mt, rns.guard_slowdown(Mt, k), color=c, label=f"k = T/t1 = {k}")
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xlabel("модуль часового ККЗ Mt")
    ax.set_ylabel("dT = 1 + k/Mt")
    ax.set_title("(7): уповільнення через захисний інтервал")
    ax.legend()
    save(fig, "e9_guard_slowdown.png")

    # Який модуль ставити в часовий ККЗ: dT мінімальне для найбільшого Mt, але абсолютна швидкість — навпаки
    rows = []
    for Mt_ in moduli:
        rows.append({"модуль у часовому ККЗ": Mt_, "T*_RNS, пс": Mt_ * 1 + 10, "dT": round(rns.guard_slowdown(Mt_, 10), 3),
                     "BR, Тбіт/с": round(rns.bit_rate(moduli, Mt_, t1, Tg) / 1e12, 4)})
    df2 = pd.DataFrame(rows)
    table(df2, "e9_time_module_choice")
    out(df2.to_string(index=False))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.bar([str(m) for m in moduli], df2["dT"], color=[BLUE if m == 23 else GREY for m in moduli])
    a1.set_title("Відносне уповільнення dT (менше — краще)")
    a2.bar([str(m) for m in moduli], df2["BR, Тбіт/с"], color=[BLUE if m == 23 else GREY for m in moduli])
    a2.set_title("Абсолютна швидкість BR, Тбіт/с (більше — краще)")
    for a in (a1, a2):
        a.set_xlabel("модуль, що передається в часовому ККЗ")
        a.grid(axis="x", visible=False)
    save(fig, "e9_time_module_choice.png")


# =====================================================================================
def e10_power_of_two():
    out("\n=== E10. Алфавіти СЗК з ємністю, близькою до 2^n (задача з розділу «Обговорення») ===")
    candidates = range(2, 32)
    best = {}
    for N in (2, 3, 4, 5):
        for combo in combinations(candidates, N):
            try:
                rns.check_moduli(combo)
            except ValueError:
                continue
            V = prod(combo)
            n = int(np.floor(log2(V)))
            if not 8 <= n <= 20:
                continue
            waste = V / 2 ** n - 1   # частка «зайвих» символів понад 2^n
            if n not in best or waste < best[n][0]:
                best[n] = (waste, combo, V)
    rows = [{"n (біт)": n, "модулі": str(list(c)), "V(RNS)": V, "2^n": 2 ** n,
             "надлишок символів, %": round(w * 100, 3), "надлишок, біт": round(log2(V) - n, 4)}
            for n, (w, c, V) in sorted(best.items())]
    df = pd.DataFrame(rows)
    table(df, "e10_power_of_two")
    out(df.to_string(index=False))
    out(f"Для порівняння табл. 3 статті: V = 39468, 2^15 = 32768, надлишок {39468 / 32768 * 100 - 100:.1f}% символів")


if __name__ == "__main__":
    e1_encode_decode()
    e2_fault_tolerance()
    e3_decoder_mod3()
    e4_redundancy()
    e5_figure1()
    e6_figure2()
    e7_figure3()
    e8_figure4()
    e9_formulas()
    e10_power_of_two()
    (RES / "protocol.txt").write_text("\n".join(LOG), encoding="utf-8")
