"""
Глава 2.1. Теорема Байеса.
  (а) приклад книги: тест на хворобу з точністю 95% при поширеності 1% — апостеріорна ймовірність;
  (б) як апостеріорна ймовірність залежить від поширеності та точності тесту;
  (в) байєсівське оновлення переконань: монетка з Beta-апріорним розподілом, MLE vs MAP.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()


def posterior(prev, sens, spec):
    """P(хворий | тест +) = P(+|хв)·P(хв) / [P(+|хв)·P(хв) + P(+|здор)·P(здор)]."""
    return sens * prev / (sens * prev + (1 - spec) * (1 - prev))


if __name__ == "__main__":
    p = posterior(0.01, 0.95, 0.95)
    T.log(f"(а) Тест 95%, поширеність 1%: P(хворий | +) = {p:.4f} ≈ {p * 100:.1f}%")
    T.log("    Інтуїція підказує 95%, але з 10 000 людей 100 хворих (95 позитивних) і 9900 здорових "
          "(495 хибно позитивних): 95 / (95 + 495) ≈ 16%.")
    p2 = posterior(p, 0.95, 0.95)
    T.log(f"    Повторний незалежний позитивний тест: P = {p2:.4f} — апостеріорне стає новим апріорним.")

    rows = [{"поширеність": prev, **{f"точність {a:.0%}": posterior(prev, a, a) for a in (0.9, 0.95, 0.99, 0.999)}}
            for prev in (0.0001, 0.001, 0.01, 0.05, 0.1, 0.3)]
    T.table(pd.DataFrame(rows), "posterior_table", ".3f")

    prev = np.logspace(-4, 0, 300)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for a, c in zip((0.9, 0.95, 0.99, 0.999), C.PALETTE):
        ax.semilogx(prev, posterior(prev, a, a), color=c, label=f"чутливість = специфічність = {a:.1%}")
    ax.axvline(0.01, color=C.INK2, ls=":", lw=1)
    ax.plot(0.01, p, "o", color=C.RED, ms=8)
    ax.annotate(f"приклад книги: {p:.1%}", (0.01, p), xytext=(10, -14), textcoords="offset points")
    ax.set_xlabel("апріорна ймовірність (поширеність хвороби)")
    ax.set_ylabel("P(хворий | тест позитивний)")
    ax.set_title("Теорема Байеса: рідкісна хвороба та точний тест")
    ax.legend(fontsize=8)
    T.save(fig, "disease_test")

    # (в) Монетка: справжня ймовірність орла 0.7, апріорний розподіл Beta(2, 2)
    theta, a0, b0 = 0.7, 2, 2
    flips = np.random.binomial(1, theta, size=200)
    grid = np.linspace(0, 1, 500)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rows = []
    for n, c in zip((0, 1, 5, 20, 50, 200), [C.GREY] + C.PALETTE):
        h = flips[:n].sum()
        a, b = a0 + h, b0 + n - h
        ax.plot(grid, stats.beta.pdf(grid, a, b), color=c, label=f"n = {n}, орлів {h}")
        rows.append({"n": n, "орлів": h, "MLE h/n": h / n if n else np.nan,
                     "MAP (a-1)/(a+b-2)": (a - 1) / (a + b - 2), "апостеріорне середнє": a / (a + b),
                     "95% інтервал": f"[{stats.beta.ppf(0.025, a, b):.3f}, {stats.beta.ppf(0.975, a, b):.3f}]"})
    ax.axvline(theta, color=C.INK, ls="--", lw=1, label="справжнє θ = 0.7")
    ax.set_xlabel("θ — ймовірність орла")
    ax.set_ylabel("апостеріорна щільність")
    ax.set_title("Байєсівське оновлення: Beta(2,2) × біноміальна правдоподібність")
    ax.legend(fontsize=8)
    T.save(fig, "coin_posterior")
    df = pd.DataFrame(rows)
    T.table(df, "coin_mle_map", ".3f")
    T.log(df.to_string(index=False))
    T.log("MLE після 1 кидка = 0 або 1 (крайність), MAP з апріорним Beta(2,2) — поміркованіша оцінка; "
          "з ростом n обидві сходяться до 0.7, а інтервал звужується як 1/√n.")
    T.close()
