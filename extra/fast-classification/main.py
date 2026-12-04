"""
Відтворення та чисельна перевірка статті «Обґрунтування швидких алгоритмів класифікації на множинах Big Data
за критеріями надійності і продуктивності» (Одегов, Гаджиєв, Буката, Глазунова, Кочеткова).

  E1  рис. 1–2: одновимірна дихотомія, межа рівних помилок (9) проти середини між центрами
  E2  табл. 2: порівняння алгоритмів (D = 6, A ~ U[0,1], B ~ U[0,2], N = 10 000, тест 1000 + 1000)
      + байєсівський оптимум як еталон, + повтори з різними seed (розкид)
  E3  чутливість до співвідношення масштабів σ_B/σ_A
  E4  збіжність однопрохідного навчання (4): похибка оцінок ~ 1/√N, час навчання O(N)
  E5  багато класів: послідовні дихотомії (M − 1 порівнянь) і пам'ять D·M·(M − 1) для адаптивних правил
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classifiers as CL  # noqa: E402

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


def data(n, D, rng, scale_b=2.0):
    return rng.uniform(0, 1, (n, D)), rng.uniform(0, scale_b, (n, D))


def evaluate(clf, XA, XB):
    pa, pb = clf.predict(XA), clf.predict(XB)
    e_ba = np.mean(pa == 1)          # помилка 1-го роду: об'єкт A віднесено до B
    e_ab = np.mean(pb == 0)          # помилка 2-го роду: об'єкт B віднесено до A
    refuse = (np.mean(pa == -1) + np.mean(pb == -1)) / 2
    total = (np.mean(pa != 0) + np.mean(pb != 1)) / 2
    return e_ba, e_ab, refuse, total


# =====================================================================================
def e1_one_dimension():
    out("\n=== E1. Одновимірна дихотомія: межа рівних помилок ===")
    x = np.linspace(-4, 8, 2000)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    rows = []
    for ax, (sa, sb, title) in zip(axes, ((1, 1, "рис. 1а: однаковий масштаб"), (1, 2, "рис. 1б / 2: σ_B = 2·σ_A"))):
        ma, mb = 0.0, 3.0
        pa, pb = stats.norm.pdf(x, ma, sa), stats.norm.pdf(x, mb, sb)
        mid = (ma + mb) / 2
        R = ma + sa * (mb - ma) / (sa + sb)                     # (9)/(11)
        ax.fill_between(x, pa, color=GREEN, alpha=0.25, label="клас A")
        ax.fill_between(x, pb, color=BLUE, alpha=0.25, label="клас B")
        ax.axvline(mid, color=ORANGE, ls="--", label=f"середина між центрами = {mid:.2f}")
        ax.axvline(R, color=RED, label=f"R (рівні помилки) = {R:.2f}")
        ax.set_title(title)
        ax.legend(fontsize=8)
        for name, thr in (("середина", mid), ("R за (9)", R)):
            rows.append({"випадок": title, "поріг": name, "значення": thr, "P(B/A)": stats.norm.sf(thr, ma, sa),
                         "P(A/B)": stats.norm.cdf(thr, mb, sb)})
    save(fig, "e1_threshold.png")
    df = pd.DataFrame(rows)
    table(df, "e1_threshold", ".4f")
    out(df.to_string(index=False))


# =====================================================================================
def e2_table2():
    out("\n=== E2. Табл. 2: D = 6, A ~ U[0,1]^6, B ~ U[0,2]^6, N = 10 000 на клас ===")
    rng = np.random.default_rng(2023)
    D, N, NT = 6, 10000, 1000
    XA, XB = data(N, D, rng)
    TA, TB = data(NT, D, rng)
    algos = [CL.KNearest(100), CL.KRandom(100), CL.CenterClassifier(), CL.AdaptiveMetric(), CL.AdaptiveRules(),
             CL.AdaptiveRulesFallback(), CL.AdaptiveMetricLogSigma(), CL.BayesUniform()]
    article = {"K найближчих сусідів": (2, 109, 5.55, 155560), "K випадкових сусідів": (5, 484, 24.45, 1618),
               "Центрів класів": (12, 137, 7.45, 11), "Адаптивних метрик": (61, 58, 5.95, 16),
               "Адаптивних правил": (59, 59, 5.70, 1)}
    rows = []
    for clf in algos:
        clf.fit(XA, XB)
        t0 = time.perf_counter()
        reps = 1 if isinstance(clf, CL.KNearest) else 20
        for _ in range(reps):
            e_ba, e_ab, refuse, total = evaluate(clf, TA, TB)
        dt = (time.perf_counter() - t0) / reps / (2 * NT) * 1e6
        a = article.get(clf.name)
        rows.append({"метод": clf.name, "B/A (з 1000)": round(e_ba * NT), "A/B (з 1000)": round(e_ab * NT),
                     "відмов, %": refuse * 100, "помилок, %": total * 100, "мкс на рішення (NumPy)": dt,
                     "операцій на рішення": CL.OPS_PER_DECISION[clf.name],
                     "стаття: B/A, A/B": f"{a[0]}, {a[1]}" if a else "—", "стаття: помилок, %": a[2] if a else "—"})
    df = pd.DataFrame(rows)
    table(df, "e2_table2", ".3g")
    out(df.to_string(index=False))
    from scipy.stats import binom
    p_fac = 1 / 3  # помилка одного фактора з порогом R = 2/3 для обох класів
    out(f"Перевірка: голосування 6 незалежних факторів з помилкою {p_fac:.3f}: помилка {binom.sf(3, 6, p_fac):.3f} "
        f"+ нічиї {binom.pmf(3, 6, p_fac):.3f} — значення 5.7% зі статті для незалежних факторів недосяжне")

    # Розкид по 20 незалежних вибірках (без KNN — він найповільніший)
    kinds = (CL.KRandom, CL.CenterClassifier, CL.AdaptiveMetric, CL.AdaptiveRules, CL.AdaptiveRulesFallback,
             CL.AdaptiveMetricLogSigma)
    res = {c().name: [] for c in kinds}
    for seed in range(20):
        r = np.random.default_rng(seed)
        XA, XB = data(N, D, r)
        TA, TB = data(NT, D, r)
        for C_ in kinds:
            c = C_() if C_ is not CL.KRandom else C_(100, seed)
            e = evaluate(c.fit(XA, XB), TA, TB)
            res[c.name].append(e)
    rows = [{"метод": k,
             "помилок, % (середнє ± std, 20 вибірок)":
                 f"{np.mean([e[3] for e in v]) * 100:.2f} ± {np.std([e[3] for e in v]) * 100:.2f}",
             "P(B/A), %": np.mean([e[0] for e in v]) * 100, "P(A/B), %": np.mean([e[1] for e in v]) * 100}
            for k, v in res.items()]
    table(pd.DataFrame(rows), "e2_repeats", ".3g")
    out(pd.DataFrame(rows).to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6))
    x = np.arange(len(df))
    a1.bar(x - 0.2, df["B/A (з 1000)"], 0.38, color=GREEN, label="B/A — помилка 1-го роду")
    a1.bar(x + 0.2, df["A/B (з 1000)"], 0.38, color=BLUE, label="A/B — помилка 2-го роду")
    a1.set_xticks(x, [m.replace(" ", "\n", 1) for m in df["метод"]], fontsize=8)
    a1.set_ylabel("помилок на 1000 тестових об'єктів")
    a1.set_title("Надійність: рівноправність класів")
    a1.legend(fontsize=8)
    a1.grid(axis="x", visible=False)
    a2.scatter(df["мкс на рішення (NumPy)"], df["помилок, %"], s=80,
               color=[ORANGE, GREY, YELLOW, BLUE, AQUA, VIOLET, GREEN, INK][:len(df)])
    for _, r in df.iterrows():
        a2.annotate(r["метод"], (r["мкс на рішення (NumPy)"], r["помилок, %"]), xytext=(6, 4), textcoords="offset points",
                    fontsize=8)
    a2.set_xscale("log")
    a2.set_xlabel("час на одне рішення, мкс (лог. шкала)")
    a2.set_ylabel("помилок, %")
    a2.set_title("Надійність vs продуктивність")
    save(fig, "e2_comparison.png")

    rng = np.random.default_rng(7)
    XA, XB = data(N, D, rng)
    ar = CL.AdaptiveRules().fit(XA, XB)
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for d, ax in enumerate(axes.ravel()):
        ax.hist(XA[:, d], bins=40, range=(0, 2), color=GREEN, alpha=0.55, label="A")
        ax.hist(XB[:, d], bins=40, range=(0, 2), color=BLUE, alpha=0.45, label="B")
        for v, c, lab in ((XA[:, d].mean(), GREEN, "A"), (ar.R[d], RED, "R"), (XB[:, d].mean(), BLUE, "B")):
            ax.axvline(v, color=c, lw=1.5)
            ax.text(v, ax.get_ylim()[1] * 0.93, lab, color=c, ha="center", fontweight="bold")
        ax.set_title(f"Фактор F{d + 1}", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Розподіли факторів (як рис. 3 статті): центри A, B і межа R адаптивних правил", fontweight="bold")
    save(fig, "e2_histograms.png")


# =====================================================================================
def e3_scale_ratio():
    out("\n=== E3. Вплив співвідношення масштабів σ_B/σ_A ===")
    rng = np.random.default_rng(1)
    D, N, NT = 6, 10000, 2000
    rows = []
    for k in (1.0, 1.5, 2.0, 3.0, 4.0):
        XA, XB = rng.normal(0, 1, (N, D)), rng.normal(2.0, k, (N, D))
        TA, TB = rng.normal(0, 1, (NT, D)), rng.normal(2.0, k, (NT, D))
        for C_ in (CL.CenterClassifier, CL.AdaptiveMetric, CL.AdaptiveRules, CL.AdaptiveMetricLogSigma):
            c = C_().fit(XA, XB)
            e_ba, e_ab, refuse, total = evaluate(c, TA, TB)
            rows.append({"σ_B/σ_A": k, "метод": c.name, "P(B/A), %": e_ba * 100, "P(A/B), %": e_ab * 100,
                         "помилок, %": total * 100, "перекіс P(A/B) − P(B/A), %": (e_ab - e_ba) * 100})
    df = pd.DataFrame(rows)
    table(df, "e3_scale_ratio", ".3g")
    out(df.to_string(index=False))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for (name, g), c in zip(df.groupby("метод", sort=False), (ORANGE, BLUE, AQUA, GREEN)):
        a1.plot(g["σ_B/σ_A"], g["помилок, %"], "o-", color=c, label=name)
        a2.plot(g["σ_B/σ_A"], g["перекіс P(A/B) − P(B/A), %"], "o-", color=c, label=name)
    a2.axhline(0, color=INK, lw=0.8)
    a1.set_title("Загальна помилка (гаусові класи, D = 6)")
    a2.set_title("Перекіс помилок: 0 — класи рівноправні")
    for a in (a1, a2):
        a.set_xlabel("σ_B / σ_A")
        a.legend(fontsize=8)
    a1.set_ylabel("%")
    save(fig, "e3_scale_ratio.png")


# =====================================================================================
def e4_one_pass():
    out("\n=== E4. Однопрохідне навчання (4): збіжність і час ===")
    rng = np.random.default_rng(3)
    rows = []
    for N in (100, 1000, 10000, 100000, 1000000):
        X = rng.uniform(0, 2, (N, 6))
        t0 = time.perf_counter()
        m, s = X.mean(0), X.std(0, ddof=1)
        dt = time.perf_counter() - t0
        rows.append({"N": N, "похибка середнього": np.abs(m - 1).mean(), "похибка σ": np.abs(s - 2 / np.sqrt(12)).mean(),
                     "1/√N": 1 / np.sqrt(N), "час навчання, мс": dt * 1e3})
    rs = CL.RunningStats(6)
    for x in rng.uniform(0, 2, (5000, 6)):
        rs.update(x)
    out(f"Інкрементне оновлення (4) на 5000 прикладах: середнє {rs.mean.round(3)}, σ {rs.std.round(3)} "
        f"(теорія 1.0 і {2 / np.sqrt(12):.3f})")
    df = pd.DataFrame(rows)
    table(df, "e4_one_pass", ".3g")
    out(df.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.loglog(df.N, df["похибка середнього"], "o-", color=BLUE, label="похибка оцінки середнього")
    ax.loglog(df.N, df["похибка σ"], "s-", color=ORANGE, label="похибка оцінки σ")
    ax.loglog(df.N, 0.5 * df["1/√N"], "--", color=INK, label="∝ 1/√N")
    ax.set_xlabel("кількість навчальних елементів N")
    ax.set_title("Збіжність характеристик класів при однопрохідному навчанні")
    ax.legend()
    save(fig, "e4_convergence.png")


# =====================================================================================
def e5_many_classes():
    out("\n=== E5. Багато класів: послідовні дихотомії ===")
    rng = np.random.default_rng(5)
    M, D, N = 5, 6, 5000
    centers = rng.uniform(0, 6, (M, D))
    scales = rng.uniform(0.5, 1.5, M)
    train = [rng.normal(centers[m], scales[m], (N, D)) for m in range(M)]
    test = [rng.normal(centers[m], scales[m], (1000, D)) for m in range(M)]
    pair = {}
    for a in range(M):
        for b in range(a + 1, M):
            pair[(a, b)] = CL.AdaptiveMetric().fit(train[a], train[b])

    def sequential(X):
        best = np.zeros(len(X), int)
        for c in range(1, M):
            for i in range(len(X)):
                a, b = sorted((best[i], c))
                win_b = pair[(a, b)].predict(X[i:i + 1])[0] == 1
                best[i] = b if win_b else a
        return best

    stats_ = [(t.mean(0), t.std(0, ddof=1)) for t in train]

    def global_argmin(X):
        d = np.stack([(((X - m) / s) ** 2).sum(1) for m, s in stats_], 1)
        return d.argmin(1)
    Xt = np.vstack(test)
    yt = np.repeat(np.arange(M), 1000)
    ps, pg = sequential(Xt), global_argmin(Xt)
    out(f"M = {M}: послідовні дихотомії (M − 1 = {M - 1} рішень) — точність {np.mean(ps == yt):.4f}; "
        f"глобальний мінімум адаптивної метрики — {np.mean(pg == yt):.4f}; збіг рішень {np.mean(ps == pg):.4f}")
    mem = pd.DataFrame([{"класів M": m, "факторів D": 10, "параметрів адаптивних правил D·M·(M−1)": 10 * m * (m - 1),
                         "параметрів адаптивних метрик 2·D·M": 2 * 10 * m} for m in (5, 100, 10000)])
    table(mem, "e5_memory", ".4g")
    out(mem.to_string(index=False))


if __name__ == "__main__":
    e1_one_dimension()
    e2_table2()
    e3_scale_ratio()
    e4_one_pass()
    e5_many_classes()
    (RES / "protocol.txt").write_text("\n".join(LOG), encoding="utf-8")
