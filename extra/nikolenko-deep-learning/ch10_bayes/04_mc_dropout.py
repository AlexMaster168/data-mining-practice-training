"""
Глава 10.5. Байєсівські нейронні мережі та дропаут (Gal & Ghahramani, 2016): дропаут, увімкнений під час
передбачення (MC dropout), — це варіаційне наближення апостеріорного розподілу ваг. T стохастичних проходів
дають середнє передбачення і оцінку невизначеності.
  (а) 1D-регресія: невизначеність росте поза областю навчальних даних;
  (б) MNIST: повертаємо цифру «1» на кути 0…180°; передбачувальна ентропія зростає там,
      де звичайна мережа впевнено помиляється.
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
from scipy.ndimage import rotate  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
TS = 100


def mc_predict(m, x, T_=TS):
    m.train()  # дропаут увімкнено
    with torch.no_grad():
        return torch.stack([m(x) for _ in range(T_)])


if __name__ == "__main__":
    # (а) регресія
    xs = np.concatenate([np.random.uniform(-4, -1, 60), np.random.uniform(1, 3, 40)])
    ys = np.sin(xs) * 2 + 0.2 * np.random.randn(len(xs))
    reg = nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, 1))
    opt = torch.optim.Adam(reg.parameters(), 1e-2, weight_decay=1e-4)
    Xt, Yt = torch.tensor(xs, dtype=torch.float32)[:, None], torch.tensor(ys, dtype=torch.float32)[:, None]
    for _ in range(3000):
        loss = F.mse_loss(reg(Xt), Yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    grid = torch.linspace(-7, 7, 400)[:, None]
    P = mc_predict(reg, grid).squeeze(2).numpy()
    mean, std = P.mean(0), P.std(0)
    g = grid.numpy().ravel()
    inside = ((g > -4) & (g < -1)) | ((g > 1) & (g < 3))
    T.log(f"(а) середнє std передбачення: в області даних {std[inside].mean():.3f}, поза нею {std[~inside].mean():.3f}")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(g, mean - 2 * std, mean + 2 * std, color=C.BLUE, alpha=0.2, label="±2σ (MC dropout, T = 100)")
    ax.plot(g, mean, color=C.BLUE, label="середнє передбачення")
    ax.plot(g, 2 * np.sin(g), color=C.INK, ls="--", lw=1, label="справжня функція")
    ax.scatter(xs, ys, s=12, color=C.ORANGE, zorder=3, label="навчальні дані")
    ax.set_ylim(-5, 5)
    ax.set_title("MC dropout: невизначеність зростає поза даними")
    ax.legend(fontsize=8)
    T.save(fig, "regression")

    # (б) MNIST, повернута одиниця
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1),
                        nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * 49, 128), nn.ReLU(),
                        nn.Dropout(0.5), nn.Linear(128, 10))
    U.fit(net, torch.optim.Adam(net.parameters(), 1e-3), Xtr, ytr, Xte, yte, epochs=2, log=T.log)
    one = Xte[(yte == 1).nonzero()[0, 0], 0].numpy()
    angles = np.arange(0, 181, 15)
    imgs = torch.tensor(np.stack([np.clip(rotate(one, a, reshape=False, order=1), 0, 1) for a in angles]),
                        dtype=torch.float32)[:, None]
    net.eval()
    with torch.no_grad():
        p_det = F.softmax(net(imgs), 1).numpy()
    p_mc = F.softmax(mc_predict(net, imgs), 2).numpy()
    pm = p_mc.mean(0)
    ent = -(pm * np.log(pm + 1e-12)).sum(1)
    rows = [{"кут": a, "детерміноване: клас": int(p_det[i].argmax()), "детерміноване: впевненість": p_det[i].max(),
             "MC: клас": int(pm[i].argmax()), "MC: середня ймовірність": pm[i].max(), "передбачувальна ентропія": ent[i]}
            for i, a in enumerate(angles)]
    df = pd.DataFrame(rows)
    T.table(df, "rotated_one", ".3f")
    T.log(df.to_string(index=False))
    fig = plt.figure(figsize=(13, 5.5))
    for i, a in enumerate(angles):
        ax = fig.add_axes([0.04 + i * 0.072, 0.76, 0.065, 0.2])
        ax.imshow(imgs[i, 0], cmap="gray_r")
        ax.set_title(f"{a}°", fontsize=8)
        ax.axis("off")
    ax = fig.add_axes([0.06, 0.1, 0.88, 0.58])
    for k in range(10):
        if pm[:, k].max() > 0.15:
            ax.plot(angles, pm[:, k], "o-", ms=4, label=f"клас {k}: MC-середнє")
            ax.fill_between(angles, np.percentile(p_mc[:, :, k], 10, 0), np.percentile(p_mc[:, :, k], 90, 0), alpha=0.12)
    ax.plot(angles, ent / np.log(10), "k--", label="ентропія / log 10")
    ax.set_xlabel("кут повороту цифри «1», градуси")
    ax.set_ylabel("ймовірність")
    ax.set_title("MC dropout на повернутій одиниці: смуги — 10–90 перцентилі по 100 проходах")
    ax.legend(fontsize=8, loc="center right")
    fig.savefig(T.img / f"{T.name}_rotated_one.png", bbox_inches="tight")
    plt.close(fig)
    T.close()
