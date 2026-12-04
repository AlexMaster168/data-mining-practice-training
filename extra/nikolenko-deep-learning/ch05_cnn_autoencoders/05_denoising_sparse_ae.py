"""
Глава 5.5. Різновиди автокодувальників з книги:
  * шумозаглушувальний (denoising) AE: на вході зашумлена цифра, ціль — чиста;
  * розріджений (sparse) AE з KL-штрафом Σ KL(ρ || ρ̂_j) на середню активацію прихованих нейронів (ρ = 0.05),
    порівняння розподілу активацій і навчених ознак (ваги кодувальника як зображення) зі звичайним AE.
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

T = C.Task(__file__)
C.seed_all()
H, RHO = 196, 0.05


class Shallow(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(784, H)
        self.dec = nn.Linear(H, 784)

    def forward(self, x):
        h = torch.sigmoid(self.enc(x))
        return torch.sigmoid(self.dec(h)), h


def train(X, noise=0.0, beta=0.0, epochs=6):
    torch.manual_seed(0)
    m = Shallow()
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            x = X[perm[i:i + 128]]
            xin = torch.clamp(x + noise * torch.randn_like(x), 0, 1) if noise else x
            rec, h = m(xin)
            loss = nn.functional.binary_cross_entropy(rec, x)
            if beta:
                rh = h.mean(0).clamp(1e-6, 1 - 1e-6)
                kl = (RHO * torch.log(RHO / rh) + (1 - RHO) * torch.log((1 - RHO) / (1 - rh))).sum()
                loss = loss + beta * kl / H
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


if __name__ == "__main__":
    Xtr, _, Xte, _ = C.mnist_tensors()
    Xtr = Xtr.view(len(Xtr), -1)
    Xte = Xte.view(len(Xte), -1)

    # Шумозаглушувальний AE
    dae = train(Xtr, noise=0.5)
    plain = train(Xtr)
    rows = []
    fig, axes = plt.subplots(4, 8, figsize=(11, 6))
    torch.manual_seed(1)
    for r_noise, sigma in enumerate((0.3, 0.5)):
        noisy = torch.clamp(Xte + sigma * torch.randn_like(Xte), 0, 1)
        with torch.no_grad():
            den, _ = dae(noisy)
            pr, _ = plain(noisy)
        rows.append({"σ шуму": sigma, "MSE зашумленого": ((noisy - Xte) ** 2).mean().item(),
                     "MSE звичайного AE": ((pr - Xte) ** 2).mean().item(),
                     "MSE denoising AE": ((den - Xte) ** 2).mean().item()})
        for j in range(8):
            axes[2 * r_noise, j].imshow(noisy[j].view(28, 28), cmap="gray_r")
            axes[2 * r_noise + 1, j].imshow(den[j].view(28, 28), cmap="gray_r")
        axes[2 * r_noise, 0].set_ylabel(f"шум σ={sigma}")
        axes[2 * r_noise + 1, 0].set_ylabel("denoising AE")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Шумозаглушувальний автокодувальник (навчений на σ = 0.5)", fontweight="bold")
    T.save(fig, "denoising")
    df = pd.DataFrame(rows)
    T.table(df, "denoising", ".4f")
    T.log(df.to_string(index=False))

    # Розріджений AE
    sparse = train(Xtr, beta=3.0)
    with torch.no_grad():
        _, h_plain = plain(Xte[:2000])
        _, h_sparse = sparse(Xte[:2000])
        mse_p = ((plain(Xte)[0] - Xte) ** 2).mean().item()
        mse_s = ((sparse(Xte)[0] - Xte) ** 2).mean().item()
    T.log(f"\nСередня активація прихованих нейронів: звичайний {h_plain.mean():.3f}, розріджений {h_sparse.mean():.3f} "
          f"(ціль ρ = {RHO}); MSE відновлення {mse_p:.4f} vs {mse_s:.4f}")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(h_plain.numpy().ravel(), bins=60, color=C.ORANGE, alpha=0.6, density=True, label="звичайний AE")
    ax.hist(h_sparse.numpy().ravel(), bins=60, color=C.BLUE, alpha=0.6, density=True, label="розріджений AE (ρ = 0.05)")
    ax.set_yscale("log")
    ax.set_xlabel("активація прихованого нейрона")
    ax.set_title("Розподіл активацій: KL-штраф робить більшість нейронів «погашеними»")
    ax.legend()
    T.save(fig, "sparsity")
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5))
    for ax, m, title in ((axes[0], plain, "звичайний AE"), (axes[1], sparse, "розріджений AE")):
        W = m.enc.weight.detach().numpy()[:48]
        tiles = np.vstack([np.hstack([w.reshape(28, 28) / np.abs(w).max() for w in W[r * 16:(r + 1) * 16]])
                           for r in range(3)])
        ax.imshow(tiles, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(f"Ознаки (ваги кодувальника): {title}")
        ax.axis("off")
    T.save(fig, "features")
    T.close()
