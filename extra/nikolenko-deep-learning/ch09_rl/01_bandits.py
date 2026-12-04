"""
Глава 9.1. Навчання з підкріпленням: дилема «дослідження — використання» на багаторукому бандиті.
10 ручок з виграшами N(μ_k, 1), μ_k ~ N(0, 1). Стратегії: жадібна, ε-жадібна (0.01, 0.1), UCB1, семплювання Томпсона.
Метрики, усереднені по 500 задачах: середня нагорода, частка оптимальних дій, кумулятивне «шкодування» (regret).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
K, STEPS, RUNS = 10, 1000, 500


def run(policy, rng, eps=0.0):
    mu = rng.normal(0, 1, K)
    best = mu.argmax()
    Q, N = np.zeros(K), np.zeros(K)
    m0, prec = np.zeros(K), np.ones(K)   # апостеріорні параметри для Томпсона (відома дисперсія 1, апріорне N(0,1))
    rew, opt = np.zeros(STEPS), np.zeros(STEPS)
    for t in range(STEPS):
        if policy == "eps":
            a = rng.integers(K) if rng.random() < eps else int(np.argmax(Q + rng.random(K) * 1e-9))
        elif policy == "ucb":
            a = t if t < K else int(np.argmax(Q + np.sqrt(2 * np.log(t + 1) / N)))
        else:
            a = int(np.argmax(rng.normal(m0, 1 / np.sqrt(prec))))
        r = rng.normal(mu[a], 1)
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        m0[a] = (m0[a] * prec[a] + r) / (prec[a] + 1)
        prec[a] += 1
        rew[t], opt[t] = r, a == best
    return rew, opt, mu


if __name__ == "__main__":
    policies = {"жадібна": ("eps", 0.0), "ε-жадібна, ε = 0.01": ("eps", 0.01), "ε-жадібна, ε = 0.1": ("eps", 0.1),
                "UCB1": ("ucb", 0.0), "семплювання Томпсона": ("ts", 0.0)}
    res = {}
    for name, (p, eps) in policies.items():
        rng = np.random.default_rng(0)
        R, O, REG = [], [], []
        for _ in range(RUNS):
            rew, opt, mu = run(p, rng, eps)
            R.append(rew)
            O.append(opt)
            REG.append(np.cumsum(mu.max() - rew))  # шкодування відносно найкращої ручки
        res[name] = (np.mean(R, 0), np.mean(O, 0), np.mean(REG, 0))
    rows = [{"стратегія": n, "середня нагорода (останні 200)": r[-200:].mean(),
             "оптимальних дій (останні 200)": o[-200:].mean(),
             "кумулятивне шкодування за 1000 кроків": g[-1]} for n, (r, o, g) in res.items()]
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".3f")
    T.log(df.to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    for (name, (r, o, g)), c in zip(res.items(), C.PALETTE):
        axes[0].plot(np.convolve(r, np.ones(20) / 20, "valid"), color=c, label=name)
        axes[1].plot(np.convolve(o, np.ones(20) / 20, "valid"), color=c, label=name)
        axes[2].plot(g, color=c, label=name)
    axes[0].set_title("Середня нагорода")
    axes[1].set_title("Частка оптимальних дій")
    axes[2].set_title("Кумулятивне шкодування (regret)")
    for a in axes:
        a.set_xlabel("крок")
        a.legend(fontsize=7.5)
    T.save(fig, "bandits")
    T.close()
