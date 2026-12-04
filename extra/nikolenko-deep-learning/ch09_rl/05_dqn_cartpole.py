"""
Глава 9.3. Від TD-Gammon до DQN (Mnih et al., 2015) — глибоке Q-навчання на CartPole.
Ключові трюки DQN: буфер відтворення досвіду (experience replay) і цільова мережа (target network),
що оновлюється рідко. Порівнюємо повний DQN з варіантами без цих трюків (3 запуски кожного).
"""
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
from cartpole import CartPole  # noqa: E402

T = C.Task(__file__)
torch.set_num_threads(1)
EPISODES, GAMMA, BS = 250, 0.99, 64


def qnet():
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))


def train(replay=True, target=True, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = CartPole(seed)
    q, q_t = qnet(), qnet()
    q_t.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    buf = deque(maxlen=50000 if replay else BS)
    returns, step = [], 0
    for ep in range(EPISODES):
        s, total, done = env.reset(), 0, False
        while not done:
            eps = max(0.02, 1.0 - step / 5000)
            a = int(rng.integers(2)) if rng.random() < eps else int(q(torch.from_numpy(s)).argmax())
            s2, r, fail, trunc = env.step(a)
            buf.append((s, a, r, s2, float(fail)))
            s, total, done, step = s2, total + r, fail or trunc, step + 1
            if len(buf) >= BS:
                batch = [buf[i] for i in rng.integers(len(buf), size=BS)] if replay else list(buf)[-BS:]
                S, A, R, S2, D = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*batch))
                with torch.no_grad():
                    nxt = (q_t if target else q)(S2).max(1).values
                y = R + GAMMA * nxt * (1 - D)
                pred = q(S).gather(1, A.long().unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if target and step % 500 == 0:
                q_t.load_state_dict(q.state_dict())
        returns.append(total)
    return np.array(returns)


if __name__ == "__main__":
    variants = {"DQN (replay + target)": (True, True), "без цільової мережі": (True, False),
                "без буфера відтворення": (False, True)}
    res, rows = {}, []
    for name, (rp, tg) in variants.items():
        t0 = time.time()
        runs = [train(rp, tg, seed) for seed in range(3)]
        res[name] = runs
        last = [r[-50:].mean() for r in runs]
        rows.append({"варіант": name, "середня тривалість епізоду (останні 50)": np.mean(last),
                     "мін по запусках": np.min(last), "макс по запусках": np.max(last),
                     "епізодів з 500 кроками (останні 50)": np.mean([np.mean(r[-50:] >= 500) for r in runs])})
        T.log(f"{name}: {np.round(last, 1).tolist()} ({time.time() - t0:.0f} с)")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".1f")
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for (name, runs), c in zip(res.items(), (C.BLUE, C.ORANGE, C.AQUA)):
        R = np.array(runs)
        m = np.array([np.convolve(r, np.ones(10) / 10, "valid") for r in R])
        ax.plot(m.mean(0), color=c, label=name)
        ax.fill_between(range(m.shape[1]), m.min(0), m.max(0), color=c, alpha=0.12)
    ax.axhline(500, color=C.INK2, ls=":", label="максимум (500 кроків)")
    ax.set_xlabel("епізод")
    ax.set_ylabel("тривалість епізоду (згладжено)")
    ax.set_title("DQN на CartPole: роль experience replay і target network")
    ax.legend(fontsize=8)
    T.save(fig, "returns")
    T.close()
