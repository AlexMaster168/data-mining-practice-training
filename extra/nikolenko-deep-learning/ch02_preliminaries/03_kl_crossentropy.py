"""
Глава 2.3. Відстань Кульбака — Лейблера та перехресна ентропія.
  * H(p, q) = H(p) + KL(p || q): мінімізація перехресної ентропії = мінімізація KL;
  * KL несиметрична: наближаємо бімодальний розподіл p однією гаусіаною q
      - KL(p || q) («прямий», як у MLE) — q накриває обидві моди (mean-seeking);
      - KL(q || p) («зворотний», як у варіаційному виведенні, гл. 10) — q сідає на одну моду (mode-seeking).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats, optimize  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
x = np.linspace(-8, 8, 4001)
dx = x[1] - x[0]
p = 0.5 * stats.norm.pdf(x, -2.5, 0.8) + 0.5 * stats.norm.pdf(x, 2.5, 0.8)


def kl(a, b):
    a, b = np.maximum(a, 1e-300), np.maximum(b, 1e-300)
    return np.sum(a * np.log(a / b)) * dx


def q_of(params):
    mu, log_s = params
    return stats.norm.pdf(x, mu, np.exp(log_s))


if __name__ == "__main__":
    # Дискретний приклад: перехресна ентропія = ентропія + KL
    pd_ = np.array([0.5, 0.25, 0.125, 0.125])
    rows = []
    for qd in (np.array([0.5, 0.25, 0.125, 0.125]), np.full(4, 0.25), np.array([0.7, 0.1, 0.1, 0.1])):
        H = -np.sum(pd_ * np.log2(pd_))
        CE = -np.sum(pd_ * np.log2(qd))
        KLd = np.sum(pd_ * np.log2(pd_ / qd))
        rows.append({"q": str(qd), "H(p), біт": H, "H(p,q), біт": CE, "KL(p||q), біт": KLd, "H + KL": H + KLd})
    df = pd.DataFrame(rows)
    T.table(df, "cross_entropy", ".4f")
    T.log(df.to_string(index=False))

    fwd = optimize.minimize(lambda w: kl(p, q_of(w)), [0.5, 0.0], method="Nelder-Mead").x
    rev1 = optimize.minimize(lambda w: kl(q_of(w), p), [1.0, -0.5], method="Nelder-Mead").x
    rev2 = optimize.minimize(lambda w: kl(q_of(w), p), [-1.0, -0.5], method="Nelder-Mead").x
    T.log(f"\nKL(p||q) мінімум: μ = {fwd[0]:.3f}, σ = {np.exp(fwd[1]):.3f} (моменти p: μ = 0, σ = "
          f"{np.sqrt(np.sum(p * x ** 2) * dx):.3f})")
    T.log(f"KL(q||p) мінімуми: μ = {rev1[0]:.3f}, σ = {np.exp(rev1[1]):.3f} та μ = {rev2[0]:.3f}")
    T.log(f"KL(p||q_fwd) = {kl(p, q_of(fwd)):.3f}, KL(q_fwd||p) = {kl(q_of(fwd), p):.3f} — несиметричність")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(x, p, color=C.GREY, alpha=0.5, label="p(x) — суміш двох гаусіан")
    ax.plot(x, q_of(fwd), color=C.BLUE, lw=2, label="argmin KL(p||q): накриває обидві моди")
    ax.plot(x, q_of(rev1), color=C.ORANGE, lw=2, ls="--", label="argmin KL(q||p): сідає на одну моду")
    ax.plot(x, q_of(rev2), color=C.ORANGE, lw=1, ls=":", label="другий локальний мінімум KL(q||p)")
    ax.set_xlim(-6, 6)
    ax.set_title("Несиметричність відстані Кульбака — Лейблера")
    ax.legend(fontsize=8)
    T.save(fig, "kl_asymmetry")

    # Лог-втрата для бінарної класифікації: чому перехресна ентропія, а не квадрат помилки
    pr = np.linspace(0.001, 0.999, 500)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(pr, -np.log(pr), color=C.BLUE, label="перехресна ентропія −log p(y=1)")
    ax.plot(pr, (1 - pr) ** 2, color=C.ORANGE, label="квадрат помилки (1 − p)²")
    ax.set_xlabel("передбачена ймовірність правильного класу")
    ax.set_ylabel("штраф")
    ax.set_title("Впевнена помилка: −log p → ∞, квадрат ≤ 1")
    ax.legend()
    T.save(fig, "logloss_vs_mse")
    T.close()
