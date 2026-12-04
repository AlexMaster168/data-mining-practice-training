"""
Глава 9.5. Градієнт за стратегіями (REINFORCE, Williams, 1992): ∇J = E[Σ_t ∇log π(a_t|s_t) · (G_t − b)].
CartPole; стратегія — нейромережа з softmax на виході. Порівнюємо без базової лінії (b = 0) і з базовою лінією
(нормування повернень) — базова лінія не змінює очікуваний градієнт, але зменшує його дисперсію.
"""
import sys
import time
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
EPISODES, GAMMA = 600, 0.99


def train(baseline, seed):
    torch.manual_seed(seed)
    env = CartPole(seed)
    pi = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
    opt = torch.optim.Adam(pi.parameters(), lr=1e-2)
    lengths, grad_var = [], []
    for ep in range(EPISODES):
        s, done, logps, rews = env.reset(), False, [], []
        while not done:
            dist = torch.distributions.Categorical(logits=pi(torch.from_numpy(s)))
            a = dist.sample()
            logps.append(dist.log_prob(a))
            s, r, fail, trunc = env.step(int(a))
            rews.append(r)
            done = fail or trunc
        G, g = [], 0.0
        for r in reversed(rews):
            g = r + GAMMA * g
            G.insert(0, g)
        G = torch.tensor(G)
        adv = (G - G.mean()) / (G.std() + 1e-8) if baseline else G
        loss = -(torch.stack(logps) * adv).sum()
        opt.zero_grad()
        loss.backward()
        grad_var.append(sum(p.grad.norm() ** 2 for p in pi.parameters()).item())
        opt.step()
        lengths.append(len(rews))
    return np.array(lengths), np.array(grad_var)


if __name__ == "__main__":
    res, rows = {}, []
    for bl in (False, True):
        name = "з базовою лінією" if bl else "без базової лінії"
        t0 = time.time()
        runs = [train(bl, s) for s in range(3)]
        res[name] = runs
        L = np.array([r[0] for r in runs])
        rows.append({"варіант": name, "тривалість (останні 50)": L[:, -50:].mean(),
                     "перший епізод з 500 кроками (середнє)": np.mean(
                         [np.argmax(run >= 500) if (run >= 500).any() else np.nan for run in L]),
                     "медіана ‖∇‖² за навчання": np.median(np.concatenate([r[1] for r in runs]))})
        T.log(f"{name}: тривалість останніх 50 епізодів {L[:, -50:].mean(axis=1).round(1).tolist()} "
              f"({time.time() - t0:.0f} с)")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".1f")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for (name, runs), c in zip(res.items(), (C.ORANGE, C.BLUE)):
        L = np.array([np.convolve(r[0], np.ones(20) / 20, "valid") for r in runs])
        a1.plot(L.mean(0), color=c, label=name)
        a1.fill_between(range(L.shape[1]), L.min(0), L.max(0), color=c, alpha=0.12)
        Gv = np.array([np.convolve(r[1], np.ones(20) / 20, "valid") for r in runs])
        a2.semilogy(Gv.mean(0), color=c, label=name)
    a1.set_xlabel("епізод")
    a1.set_ylabel("тривалість епізоду")
    a1.set_title("REINFORCE на CartPole (3 запуски)")
    a2.set_xlabel("епізод")
    a2.set_ylabel("‖∇J‖²")
    a2.set_title("Розмір градієнта стратегії")
    for a in (a1, a2):
        a.legend()
    T.save(fig, "reinforce")
    T.close()
