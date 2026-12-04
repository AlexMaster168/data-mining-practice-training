"""
Глава 9.3. Навчання на різницях у часі (TD): Q-навчання проти SARSA на класичній задачі «Обрив» (Cliff Walking,
Sutton & Barto). Сітка 4×12, старт ліворуч унизу, ціль праворуч унизу, між ними — обрив (−100, повернення на старт),
кожен крок −1, ε-жадібна поведінка з ε = 0.1.
  * Q-навчання (off-policy) вчить оптимальний шлях уздовж обриву, але під час навчання часто падає;
  * SARSA (on-policy) враховує власне дослідження і вчить безпечніший обхідний шлях — більша нагорода під час навчання.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
H, W = 4, 12
START, GOAL = (3, 0), (3, 11)
ACTS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def step(s, a):
    r, c = min(max(s[0] + ACTS[a][0], 0), H - 1), min(max(s[1] + ACTS[a][1], 0), W - 1)
    if r == 3 and 0 < c < 11:
        return START, -100, False
    return (r, c), -1, (r, c) == GOAL


def eps_greedy(Q, s, eps, rng):
    return int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s] + rng.random(4) * 1e-9))


def run(method, episodes=500, alpha=0.5, eps=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((H, W, 4))
    returns = []
    for _ in range(episodes):
        s, total = START, 0
        a = eps_greedy(Q, s, eps, rng)
        for _ in range(500):
            s2, r, done = step(s, a)
            total += r
            a2 = eps_greedy(Q, s2, eps, rng)
            target = r + (0 if done else (Q[s2].max() if method == "Q-learning" else Q[s2][a2]))
            Q[s][a] += alpha * (target - Q[s][a])
            s, a = s2, a2
            if done:
                break
        returns.append(total)
    return Q, np.array(returns)


def greedy_path(Q):
    s, path = START, [START]
    for _ in range(50):
        s, _, done = step(s, int(np.argmax(Q[s])))
        path.append(s)
        if done:
            break
    return path


if __name__ == "__main__":
    res = {m: [run(m, seed=k) for k in range(20)] for m in ("Q-learning", "SARSA")}
    rows = []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.2))
    for (m, runs), c in zip(res.items(), (C.ORANGE, C.BLUE)):
        R = np.mean([r for _, r in runs], 0)
        a1.plot(np.convolve(R, np.ones(10) / 10, "valid"), color=c, label=m)
        path = greedy_path(runs[0][0])
        rows.append({"метод": m, "середня нагорода за епізод (останні 100)": R[-100:].mean(),
                     "довжина жадібного шляху": len(path) - 1})
        ys = [p[0] for p in path]
        xs = [p[1] for p in path]
        a2.plot(xs, ys, "o-", color=c, label=f"{m}: {len(path) - 1} кроків", ms=4)
    a1.set_ylim(-120, 0)
    a1.set_xlabel("епізод")
    a1.set_ylabel("сума нагород (згладжено, 20 запусків)")
    a1.set_title("Нагорода під час навчання (ε = 0.1)")
    a1.legend()
    a2.add_patch(plt.Rectangle((0.5, 2.5), 10, 1, color=C.RED, alpha=0.25))
    a2.text(5.5, 3, "ОБРИВ (−100)", ha="center", va="center", color=C.RED)
    a2.set_xlim(-0.5, 11.5)
    a2.set_ylim(3.5, -0.5)
    a2.set_title("Вивчені жадібні шляхи від старту до цілі")
    a2.legend(fontsize=8)
    T.save(fig, "cliff")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".2f")
    T.log(df.to_string(index=False))
    T.close()
