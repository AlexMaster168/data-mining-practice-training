"""
Глава 8.5. DCGAN (Radford et al., 2015) — згорткова GAN на MNIST.
Генератор: z (64) → 128·7·7 → ConvTranspose → 14×14 → ConvTranspose → 28×28; дискримінатор — дзеркальна CNN.
Трюки DCGAN: BatchNorm у генераторі, LeakyReLU у дискримінаторі, Adam (η = 2e-4, β₁ = 0.5), non-saturating втрата.
  * зразки на різних епохах (фіксований z);
  * інтерполяція в просторі z;
  * простий контроль якості: «впевненість» CNN-класифікатора на згенерованих цифрах і розподіл класів.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
Z, EPOCHS, BS = 64, 6, 128


class Gen(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(Z, 128 * 7 * 7), nn.BatchNorm1d(128 * 7 * 7), nn.ReLU())
        self.net = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Sigmoid())

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 128, 7, 7))


class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1),
                                 nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Flatten(), nn.Linear(128 * 7 * 7, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def grid(imgs, n=8):
    imgs = imgs.detach().numpy()[:, 0]
    rows = [np.hstack(list(imgs[i * n:(i + 1) * n])) for i in range(len(imgs) // n)]
    return np.vstack(rows)


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    G, D = Gen(), Disc()
    og = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    od = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    zfix = torch.randn(64, Z)
    shots, hist, t0 = {}, [], time.time()
    for ep in range(1, EPOCHS + 1):
        perm = torch.randperm(len(Xtr))
        dl, gl = [], []
        for i in range(0, len(Xtr) - BS + 1, BS):
            x = Xtr[perm[i:i + BS]]
            fake = G(torch.randn(BS, Z))
            d_loss = F.softplus(-D(x)).mean() + F.softplus(D(fake.detach())).mean()
            od.zero_grad()
            d_loss.backward()
            od.step()
            g_loss = F.softplus(-D(fake)).mean()
            og.zero_grad()
            g_loss.backward()
            og.step()
            dl.append(d_loss.item())
            gl.append(g_loss.item())
        hist.append((ep, np.mean(dl), np.mean(gl)))
        T.log(f"  епоха {ep}: D loss {np.mean(dl):.3f}, G loss {np.mean(gl):.3f} ({time.time() - t0:.0f} с)")
        if ep in (1, 3, EPOCHS):
            G.eval()
            with torch.no_grad():
                shots[ep] = grid(G(zfix))
            G.train()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (ep, g) in zip(axes, shots.items()):
        ax.imshow(g, cmap="gray_r")
        ax.set_title(f"епоха {ep}")
        ax.axis("off")
    fig.suptitle("DCGAN на MNIST: однаковий z на різних етапах навчання", fontweight="bold")
    T.save(fig, "samples")

    G.eval()
    with torch.no_grad():
        za, zb = torch.randn(1, Z), torch.randn(1, Z)
        inter = G(torch.cat([(1 - t) * za + t * zb for t in np.linspace(0, 1, 10)]))
    fig, axes = plt.subplots(1, 10, figsize=(12, 1.6))
    for ax, im in zip(axes, inter):
        ax.imshow(im[0], cmap="gray_r")
        ax.axis("off")
    fig.suptitle("Інтерполяція в просторі z", fontweight="bold")
    T.save(fig, "interpolation")

    # Оцінка якості: класифікатор, навчений на справжніх цифрах
    torch.manual_seed(0)
    clf = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1),
                        nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 49, 10))
    U.fit(clf, torch.optim.Adam(clf.parameters(), 1e-3), Xtr, ytr, Xte, yte, epochs=1, log=lambda *_: None)
    clf.eval()
    with torch.no_grad():
        gen = G(torch.randn(5000, Z))
        p_gen = torch.softmax(clf(gen), 1)
        p_real = torch.softmax(clf(Xte[:5000]), 1)
    conf_gen, conf_real = p_gen.max(1).values.mean().item(), p_real.max(1).values.mean().item()
    dist = np.bincount(p_gen.argmax(1).numpy(), minlength=10) / 5000
    T.log(f"Середня впевненість класифікатора: справжні {conf_real:.3f}, згенеровані {conf_gen:.3f}")
    T.log("Розподіл класів згенерованих цифр: " + ", ".join(f"{k}: {v:.2f}" for k, v in enumerate(dist)))
    T.table(pd.DataFrame({"цифра": range(10), "частка серед згенерованих": dist}), "class_distribution", ".3f")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(range(10), dist, color=C.BLUE)
    ax.axhline(0.1, color=C.INK2, ls=":", label="рівномірно (0.1)")
    ax.set_xticks(range(10))
    ax.set_xlabel("цифра (за класифікатором)")
    ax.set_title("Чи генерує DCGAN усі цифри (перевірка на схлопування мод)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    T.save(fig, "class_distribution")
    T.close()
