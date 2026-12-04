"""
Глава 5.3. Приклад: згортки для розпізнавання цифр.
  * LeNet-подібна CNN (conv32-pool-conv64-pool-fc128) проти MLP 784-256-256-10;
  * навчені фільтри першого шару та карти ознак на одній цифрі;
  * стійкість до зсуву: зсуваємо тестові цифри на k пікселів — CNN зі спільними вагами та пулінгом
    деградує повільніше за MLP.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 5, padding=2)
        self.c2 = nn.Conv2d(32, 64, 5, padding=2)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10))

    def features(self, x):
        a1 = torch.relu(self.c1(x))
        a2 = torch.relu(self.c2(nn.functional.max_pool2d(a1, 2)))
        return a1, a2

    def forward(self, x):
        _, a2 = self.features(x)
        return self.fc(nn.functional.max_pool2d(a2, 2))


def shift(X, dx):
    return torch.roll(X, shifts=dx, dims=3)


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    models = {"CNN (LeNet)": LeNet(), "MLP 784-256-256-10": U.MLP([784, 256, 256, 10])}
    rows = []
    for name, m in models.items():
        T.log(f"\n{name}: параметрів {U.count_params(m):,}")
        h = U.fit(m, torch.optim.Adam(m.parameters(), lr=1e-3), Xtr, ytr, Xte, yte, epochs=3, bs=128, log=T.log)
        rows.append({"модель": name, "параметрів": U.count_params(m), "test acc": h[-1]["test_acc"]})
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")

    shifts = range(0, 7)
    res = {name: [U.evaluate(m, shift(Xte, s), yte)[1] for s in shifts] for name, m in models.items()}
    T.table(pd.DataFrame({"зсув, пікс.": list(shifts), **res}), "shift_robustness", ".4f")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (name, acc), c in zip(res.items(), (C.BLUE, C.ORANGE)):
        ax.plot(list(shifts), acc, "o-", color=c, label=name)
    ax.set_xlabel("зсув тестових зображень праворуч, пікселів")
    ax.set_ylabel("точність")
    ax.set_title("Стійкість до зсуву: CNN vs MLP")
    ax.legend()
    T.save(fig, "shift_robustness")
    T.log("Точність при зсуві: " + ", ".join(f"{n}: {np.round(a, 3).tolist()}" for n, a in res.items()))

    cnn = models["CNN (LeNet)"]
    W = cnn.c1.weight.detach().numpy()[:, 0]
    fig, axes = plt.subplots(4, 8, figsize=(9, 4.8))
    for ax, w in zip(axes.ravel(), W):
        ax.imshow(w, cmap="RdBu_r", vmin=-np.abs(w).max(), vmax=np.abs(w).max())
        ax.axis("off")
    fig.suptitle("Навчені фільтри 5×5 першого згорткового шару", fontweight="bold")
    T.save(fig, "filters")

    x = Xte[:1]
    with torch.no_grad():
        a1, a2 = cnn.features(x)
    fig, axes = plt.subplots(3, 9, figsize=(13, 4.8))
    axes[0, 0].imshow(x[0, 0], cmap="gray_r")
    axes[0, 0].set_title("вхід")
    for i in range(8):
        axes[0, i + 1].imshow(a1[0, i], cmap="viridis")
        axes[1, i + 1].imshow(a1[0, i + 8], cmap="viridis")
        axes[2, i + 1].imshow(a2[0, i], cmap="viridis")
    axes[1, 0].text(0.5, 0.5, "шар 1\n28×28", ha="center", va="center")
    axes[2, 0].text(0.5, 0.5, "шар 2\n14×14", ha="center", va="center")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Карти ознак CNN для однієї цифри", fontweight="bold")
    T.save(fig, "feature_maps")
    T.close()
