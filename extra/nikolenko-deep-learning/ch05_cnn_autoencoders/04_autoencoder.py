"""
Глава 5.5–5.6. Автокодувальники; приклад — кодуємо рукописні цифри.
  * автокодувальник 784–512–128–2–128–512–784: двовимірний латентний простір, порівняння з PCA;
  * якість відновлення залежно від розмірності коду (2, 8, 32) — AE проти PCA з тією ж розмірністю;
  * інтерполяція в латентному просторі.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()


class AE(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 128), nn.ReLU(),
                                 nn.Linear(128, k))
        self.dec = nn.Sequential(nn.Linear(k, 128), nn.ReLU(), nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, 784),
                                 nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(k, X, epochs=8):
    torch.manual_seed(0)
    m = AE(k)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    flat = X.view(len(X), -1)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            loss = nn.functional.binary_cross_entropy(m(X[idx]), flat[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    te_flat = Xte.view(len(Xte), -1).numpy()
    rows, models = [], {}
    pca_full = PCA(32).fit(Xtr.view(len(Xtr), -1).numpy())
    for k in (2, 8, 32):
        m = train_ae(k, Xtr)
        models[k] = m
        with torch.no_grad():
            rec = m(Xte).numpy()
        Z = pca_full.transform(te_flat)
        Z[:, k:] = 0
        rec_pca = pca_full.inverse_transform(Z)
        rows.append({"розмірність коду": k, "MSE автокодувальник": np.mean((rec - te_flat) ** 2),
                     "MSE PCA": np.mean((rec_pca - te_flat) ** 2)})
        T.log(f"k = {k:2d}: MSE AE {rows[-1]['MSE автокодувальник']:.4f}, PCA {rows[-1]['MSE PCA']:.4f}")
    df = pd.DataFrame(rows)
    T.table(df, "reconstruction", ".4f")

    with torch.no_grad():
        Zae = models[2].enc(Xte).numpy()
    Zpca = pca_full.transform(te_flat)[:, :2]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cmap = plt.get_cmap("tab10")
    for ax, Z, title in ((axes[0], Zpca, "PCA: 2 головні компоненти"), (axes[1], Zae, "Автокодувальник: 2D-код")):
        for d in range(10):
            pts = Z[yte.numpy() == d][:400]
            ax.scatter(pts[:, 0], pts[:, 1], s=5, color=cmap(d), alpha=0.6)
            c = np.median(Z[yte.numpy() == d], axis=0)
            ax.text(*c, str(d), fontsize=14, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle", fc="white", ec=cmap(d)))
        ax.set_title(title)
    T.save(fig, "latent_2d")

    idx = np.arange(10)
    fig, axes = plt.subplots(4, 10, figsize=(12, 5.2))
    for j, i in enumerate(idx):
        axes[0, j].imshow(te_flat[i].reshape(28, 28), cmap="gray_r")
        for r, k in enumerate((2, 8, 32), start=1):
            with torch.no_grad():
                axes[r, j].imshow(models[k](Xte[i:i + 1]).view(28, 28), cmap="gray_r")
    for r, lab in enumerate(["оригінал", "код 2", "код 8", "код 32"]):
        axes[r, 0].set_ylabel(lab)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Відновлення автокодувальником з різною розмірністю коду", fontweight="bold")
    T.save(fig, "reconstructions")

    m = models[2]
    a, b = Xte[yte == 1][:1], Xte[yte == 7][:1]
    with torch.no_grad():
        za, zb = m.enc(a), m.enc(b)
        frames = [m.dec((1 - t) * za + t * zb).view(28, 28) for t in np.linspace(0, 1, 10)]
    fig, axes = plt.subplots(1, 10, figsize=(12, 1.6))
    for ax, f in zip(axes, frames):
        ax.imshow(f, cmap="gray_r")
        ax.axis("off")
    fig.suptitle("Інтерполяція в 2D-латентному просторі: «1» → «7»", fontweight="bold")
    T.save(fig, "interpolation")
    T.close()
