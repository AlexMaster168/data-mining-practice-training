"""
Глава 4.2. Як ініціалізувати ваги.
Глибока мережа з 10 шарів по 256 нейронів. Дивимось на розподіл активацій по шарах:
  * N(0, 0.01²) — сигнал «згасає» до нуля;
  * N(0, 1) — tanh насичується (активації ±1), ReLU вибухає;
  * Ксав'є (Glorot) Var = 2/(n_in + n_out) — правильна для tanh;
  * He (Kaiming) Var = 2/n_in — правильна для ReLU.
Потім навчаємо такі мережі на MNIST і порівнюємо криві навчання.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
DEPTH, WIDTH = 10, 256


def deep_net(act, init):
    layers = [nn.Flatten()]
    sizes = [784] + [WIDTH] * DEPTH
    for a, b in zip(sizes[:-1], sizes[1:]):
        lin = nn.Linear(a, b)
        nn.init.zeros_(lin.bias)
        if init == "N(0, 0.01)":
            nn.init.normal_(lin.weight, 0, 0.01)
        elif init == "N(0, 1)":
            nn.init.normal_(lin.weight, 0, 1.0)
        elif init == "Xavier":
            nn.init.xavier_normal_(lin.weight)
        elif init == "He":
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
        layers += [lin, act()]
    layers.append(nn.Linear(WIDTH, 10))
    return nn.Sequential(*layers)


def layer_stats(net, x):
    stats = []
    h = x
    with torch.no_grad():
        for m in net:
            h = m(h)
            if isinstance(m, (nn.Tanh, nn.ReLU)):
                stats.append(h.flatten().numpy())
    return stats


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    x = Xtr[:1000]
    inits = ["N(0, 0.01)", "N(0, 1)", "Xavier", "He"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey="row")
    rows = []
    for r, act in enumerate((nn.Tanh, nn.ReLU)):
        for c, init in enumerate(inits):
            torch.manual_seed(0)
            st = layer_stats(deep_net(act, init), x)
            ax = axes[r, c]
            ax.boxplot([s[::50] for s in st], showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="#d8e8fb", color=C.BLUE), medianprops=dict(color=C.ORANGE))
            ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_title(f"{act.__name__}, {init}", fontsize=10)
            ax.set_xlabel("шар")
            rows.append({"активація": act.__name__, "ініціалізація": init, "std шар 1": st[0].std(),
                         "std шар 5": st[4].std(), "std шар 10": st[-1].std()})
    axes[0, 0].set_ylabel("значення активацій")
    axes[1, 0].set_ylabel("значення активацій")
    fig.suptitle("Розподіл активацій по 10 шарах при різній ініціалізації", fontweight="bold")
    T.save(fig, "activation_stats")
    df = pd.DataFrame(rows)
    T.table(df, "activation_std", ".3g")
    T.log(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    rows = []
    for ax, act in zip(axes, (nn.Tanh, nn.ReLU)):
        for init, c in zip(inits, C.PALETTE):
            torch.manual_seed(0)
            net = deep_net(act, init)
            opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
            h = U.fit(net, opt, Xtr, ytr, Xte, yte, epochs=1, bs=128, eval_every=50, max_steps=450, log=lambda *_: None)
            steps = [r["step"] for r in h]
            acc = [r["test_acc"] for r in h]
            ax.plot(steps, acc, color=c, label=init)
            rows.append({"активація": act.__name__, "ініціалізація": init, "test acc після 450 кроків": acc[-1]})
            T.log(f"  {act.__name__:5s} {init:10s}: test acc {acc[-1]:.4f}")
        ax.set_title(f"10 шарів {act.__name__}: навчання SGD")
        ax.set_xlabel("крок")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("точність на тесті")
    T.save(fig, "training")
    T.table(pd.DataFrame(rows), "training", ".4f")
    T.close()
