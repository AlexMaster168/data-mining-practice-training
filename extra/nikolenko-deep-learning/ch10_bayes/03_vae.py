"""
Глава 10.4. Варіаційний автокодувальник (VAE, Kingma & Welling, 2013) і умовний VAE (CVAE, як на рис. 10.8 книги).
Кодувальник видає μ(x), log σ²(x); z = μ + σ·ε; втрата = −ELBO = BCE(x, x̂) + KL(q(z|x) || N(0, I)).
  * 2D-латентний простір: розташування цифр і «многовид» згенерованих цифр по сітці z;
  * CVAE: умова на клас дозволяє генерувати задану цифру, а z кодує стиль (нахил, товщину);
  * порівняння з детермінованим автокодувальником (гл. 5): VAE має неперервний, «заповнений» латентний простір.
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
from scipy.stats import norm  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()
ZD, EPOCHS = 2, 10


class VAE(nn.Module):
    def __init__(self, cond=0):
        super().__init__()
        self.cond = cond
        self.enc = nn.Sequential(nn.Linear(784 + cond, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
        self.mu, self.lv = nn.Linear(256, ZD), nn.Linear(256, ZD)
        self.dec = nn.Sequential(nn.Linear(ZD + cond, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 784))

    def forward(self, x, c=None):
        h = self.enc(torch.cat([x, c], 1) if self.cond else x)
        mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.decode(z, c), mu, lv

    def decode(self, z, c=None):
        return self.dec(torch.cat([z, c], 1) if self.cond else z)  # логіти


def loss_fn(logits, x, mu, lv):
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(x)
    return rec + kl, rec, kl


def train(model, X, y):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    hist, t0 = [], time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(X))
        tot = np.zeros(3)
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            c = F.one_hot(y[idx], 10).float() if model.cond else None
            logits, mu, lv = model(X[idx], c)
            loss, rec, kl = loss_fn(logits, X[idx], mu, lv)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += np.array([loss.item(), rec.item(), kl.item()]) * len(idx)
        hist.append(tot / len(X))
        T.log(f"  епоха {ep + 1}: −ELBO {hist[-1][0]:.2f} (реконструкція {hist[-1][1]:.2f}, KL {hist[-1][2]:.2f}) "
              f"({time.time() - t0:.0f} с)")
    return np.array(hist)


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    Xtr, Xte = Xtr.view(len(Xtr), -1), Xte.view(len(Xte), -1)
    T.log("VAE:")
    vae = VAE()
    h = train(vae, Xtr, ytr)
    T.log("CVAE (умова — клас цифри):")
    cvae = VAE(cond=10)
    hc = train(cvae, Xtr, ytr)
    with torch.no_grad():
        _, mu, lv = vae(Xte)
        lt, _, _ = loss_fn(vae(Xte)[0], Xte, mu, lv)
        ct = F.one_hot(yte, 10).float()
        lc, _, _ = loss_fn(cvae(Xte, ct)[0], Xte, *cvae(Xte, ct)[1:])
    df = pd.DataFrame([{"модель": "VAE", "−ELBO на тесті (нац/цифра)": lt.item(), "KL (train, фінал)": h[-1][2]},
                       {"модель": "CVAE", "−ELBO на тесті (нац/цифра)": lc.item(), "KL (train, фінал)": hc[-1][2]}])
    T.table(df, "summary", ".2f")
    T.log(df.to_string(index=False))

    Z = mu.numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.5))
    cmap = plt.get_cmap("tab10")
    for d in range(10):
        pts = Z[yte.numpy() == d]
        a1.scatter(pts[:, 0], pts[:, 1], s=3, color=cmap(d), alpha=0.5)
        cc = np.median(pts, 0)
        a1.text(*cc, str(d), fontsize=14, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle", fc="white", ec=cmap(d)))
    a1.set_title("VAE: середні μ(x) тестових цифр у 2D")
    n = 15
    grid = norm.ppf(np.linspace(0.05, 0.95, n))            # сітка за квантилями апріорного N(0, 1)
    with torch.no_grad():
        zz = torch.tensor([[a, b] for b in grid[::-1] for a in grid], dtype=torch.float32)
        imgs = torch.sigmoid(vae.decode(zz)).view(n, n, 28, 28).numpy()
    a2.imshow(np.vstack([np.hstack(list(r)) for r in imgs]), cmap="gray_r")
    a2.set_title("Многовид цифр: декодер на сітці z ∈ квантилі N(0, I)")
    a2.axis("off")
    T.save(fig, "latent_manifold")

    torch.manual_seed(3)
    z = torch.randn(8, ZD)
    with torch.no_grad():
        rows_img = [torch.sigmoid(cvae.decode(z, F.one_hot(torch.full((8,), d), 10).float())).view(8, 28, 28).numpy()
                    for d in range(10)]
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(np.vstack([np.hstack(list(r)) for r in rows_img]), cmap="gray_r")
    ax.set_title("CVAE: рядок — задана цифра, стовпець — той самий z (стиль)")
    ax.set_yticks(np.arange(10) * 28 + 14, [str(d) for d in range(10)])
    ax.set_xticks([])
    ax.grid(False)
    T.save(fig, "cvae_samples")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for hh, name, c in ((h, "VAE", C.BLUE), (hc, "CVAE", C.ORANGE)):
        ax.plot(range(1, EPOCHS + 1), hh[:, 1], "o-", color=c, label=f"{name}: реконструкція")
        ax.plot(range(1, EPOCHS + 1), hh[:, 2], "s--", color=c, label=f"{name}: KL")
    ax.set_xlabel("епоха")
    ax.set_title("Доданки −ELBO")
    ax.legend(fontsize=8)
    T.save(fig, "elbo_terms")
    T.close()
