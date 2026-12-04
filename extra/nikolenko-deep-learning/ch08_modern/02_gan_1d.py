"""
Глава 8.3–8.4. Змагальні мережі: практичний приклад книги і трюк з логістичним сигмоїдом.
Як у книзі: генератор 1–5–1 перетворює рівномірний шум z ~ U[−5, 5] у N(−2.5, 0.5),
дискримінатор 1–10–10–1 (сильніший за генератор), SGD, η = 0.01, батч 64.
Порівнюємо функції втрат генератора:
  * minimax log(1 − D(G(z))) — «насичується», коли D впевнено відкидає підробки;
  * non-saturating −log D(G(z)) — трюк з книги, ті самі нерухомі точки, сильніший градієнт на старті;
і обчислення втрат «наївно» (σ, потім log) проти стійкого через логіти (log σ(x) = −softplus(−x)).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
torch.set_num_threads(1)  # крихітні мережі: багатопотоковість лише сповільнює
MU, STD, NOISE, BS, UPDATES, LR = -2.5, 0.5, 5.0, 64, 20000, 0.01


def nets(seed):
    torch.manual_seed(seed)
    G = nn.Sequential(nn.Linear(1, 5), nn.Tanh(), nn.Linear(5, 1))
    D = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, 1))  # логіт
    return G, D


def train(gen_loss, stable, seed=0, snapshots=(), updates=UPDATES):
    G, D = nets(seed)
    og, od = torch.optim.SGD(G.parameters(), lr=LR), torch.optim.SGD(D.parameters(), lr=LR)
    snaps, gnorm = {}, []
    for it in range(updates + 1):
        if it in snapshots:
            snaps[it] = snapshot(G, D)
        z = torch.rand(BS, 1) * 2 * NOISE - NOISE
        x = torch.randn(BS, 1) * STD + MU
        ld_real, ld_fake = D(x), D(G(z).detach())
        if stable:
            d_loss = F.softplus(-ld_real).mean() + F.softplus(ld_fake).mean()        # −log σ(l), −log(1 − σ(l))
        else:
            d_loss = -(torch.log(torch.sigmoid(ld_real)) + torch.log(1 - torch.sigmoid(ld_fake))).mean()
        od.zero_grad()
        d_loss.backward()
        od.step()
        z = torch.rand(BS, 1) * 2 * NOISE - NOISE
        lg = D(G(z))
        if gen_loss == "minimax":
            g_loss = -F.softplus(lg).mean() if stable else torch.log(1 - torch.sigmoid(lg)).mean()
        else:
            g_loss = F.softplus(-lg).mean() if stable else -torch.log(torch.sigmoid(lg)).mean()
        og.zero_grad()
        g_loss.backward()
        gnorm.append(sum(p.grad.norm() ** 2 for p in G.parameters()).sqrt().item())
        og.step()
    samples = G(torch.rand(20000, 1) * 2 * NOISE - NOISE).detach().numpy().ravel()
    return snaps, np.array(gnorm), samples


def snapshot(G, D):
    grid = torch.linspace(-6, 2, 400).unsqueeze(1)
    with torch.no_grad():
        s = G(torch.rand(20000, 1) * 2 * NOISE - NOISE).numpy().ravel()
        d = torch.sigmoid(D(grid)).numpy().ravel()
    return s, grid.numpy().ravel(), d


if __name__ == "__main__":
    shots = (0, 30, 300, 3000, UPDATES)
    snaps, gn_ns, s_ns = train("non-saturating", True, snapshots=shots)
    fig, axes = plt.subplots(1, len(shots), figsize=(18, 3.6), sharey=True)
    for ax, it in zip(axes, shots):
        s, grid, d = snaps[it]
        ax.hist(np.random.normal(MU, STD, 20000), bins=60, range=(-6, 2), density=True, color=C.GREY, alpha=0.6,
                label="справжні дані")
        ax.hist(s, bins=60, range=(-6, 2), density=True, histtype="step", color=C.BLUE, lw=1.8, label="генератор")
        ax.plot(grid, d, color=C.ORANGE, lw=1.6, label="D(x) — «це справжні»")
        ax.axhline(0.5, color=C.INK2, ls=":", lw=0.8)
        ax.set_title(f"ітерація {it}")
        ax.set_xlim(-6, 2)
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("GAN з книги: U[−5, 5] → N(−2.5, 0.5) (як рис. 8.10)", fontweight="bold")
    T.save(fig, "training_snapshots")

    rows, grads = [], {}
    for gl in ("minimax", "non-saturating"):
        for stable in (False, True):
            ms, ss, nans, gn_first, ks = [], [], 0, [], []
            for seed in range(3):
                _, gn, s = train(gl, stable, seed=seed, updates=10000)
                if not np.all(np.isfinite(s)):
                    nans += 1
                    continue
                ms.append(s.mean())
                ks.append(stats.kstest(np.random.choice(s, 2000), "norm", args=(MU, STD)).statistic)
                ss.append(s.std())
                gn_first.append(gn[:300].mean())
                if seed == 0:
                    grads[(gl, stable)] = gn
            rows.append({"втрата генератора": gl, "обчислення": "логіти (стійке)" if stable else "σ потім log",
                         "запусків із NaN (з 3)": nans,
                         "середнє вибірки G": np.mean(ms) if ms else np.nan, "std вибірки G": np.mean(ss) if ss else np.nan,
                         "KS-відстань до N(−2.5, 0.5)": np.mean(ks) if ks else np.nan,
                         "‖∇G‖ перші 300 ітерацій": np.mean(gn_first) if gn_first else np.nan})
            T.log(f"{gl:15s} {'стійке' if stable else 'наївне':7s}: {rows[-1]}")
    df = pd.DataFrame(rows)
    T.table(df, "losses", ".3f")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for (gl, stable), gn in grads.items():
        if stable:
            ax.semilogy(np.convolve(gn, np.ones(50) / 50, "valid")[:3000], color=C.BLUE if gl != "minimax" else C.ORANGE,
                        label=f"{gl}")
    ax.set_xlabel("ітерація")
    ax.set_ylabel("‖∇ параметрів генератора‖")
    ax.set_title("Насичення minimax-втрати: слабкий градієнт генератора на старті")
    ax.legend()
    T.save(fig, "generator_gradients")
    T.close()
