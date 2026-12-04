"""
Глава 8.5. Архітектури на основі GAN: проблема схлопування мод (mode collapse) і Wasserstein GAN.
Дані й архітектура — як у статті Unrolled GAN (Metz et al., 2016; посилання [545] у книзі): 8 гаусіан по колу
радіуса 2 з σ = 0.02, z ∈ R^256, генератор 2×128 ReLU, Adam (G: 1e-3, D: 1e-4, β₁ = 0.5). Дискримінатор/критик
для чесного порівняння однаковий у GAN і WGAN-GP — 3×256 ReLU.
Звичайний GAN у цій постановці схлопується в одну моду і «перескакує» між модами. WGAN-GP (Gulrajani et al., 2017)
мінімізує відстань Вассерштейна і штрафує норму градієнта критика (λ·(‖∇D‖ − 1)²) — покриває всі моди.
Метрики: скільки мод покрито (≥ 2% вибірки ближче за 0.25 до центру; сусідні центри — на відстані 1.53)
і частка точок біля мод.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()
CENTERS = np.array([[2 * np.cos(a), 2 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 9)[:-1]], np.float32)
SIG, STEPS, BS, Z, NEAR = 0.02, 8000, 256, 256, 0.25


def real(n):
    c = CENTERS[np.random.randint(8, size=n)]
    return torch.from_numpy(c + np.random.randn(n, 2).astype(np.float32) * SIG)


def generator():
    return nn.Sequential(nn.Linear(Z, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))


def discriminator():
    """Однаковий для обох моделей: 3×256 ReLU (критику WGAN-GP з одним шаром не вистачає потужності — він «розлітається»)."""
    return nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 1))


def modes_stats(x):
    d = np.linalg.norm(x[:, None] - CENTERS[None], axis=2)
    near = d.min(1) < NEAR
    counts = np.bincount(d.argmin(1)[near], minlength=8)
    return int((counts > 0.02 * len(x)).sum()), near.mean()


def train(args):
    kind, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    G, D = generator(), discriminator()
    (lr_g, lr_d), betas = ((1e-3, 1e-4), (0.5, 0.999)) if kind == "GAN" else ((1e-4, 1e-4), (0.5, 0.9))
    og = torch.optim.Adam(G.parameters(), lr_g, betas=betas)
    od = torch.optim.Adam(D.parameters(), lr_d, betas=betas)
    snaps, hist = {}, []
    n_critic = 1 if kind == "GAN" else 5
    for step in range(1, STEPS + 1):
        for _ in range(n_critic):
            x, fake = real(BS), G(torch.randn(BS, Z)).detach()
            if kind == "GAN":
                d_loss = F.softplus(-D(x)).mean() + F.softplus(D(fake)).mean()
            else:
                eps = torch.rand(BS, 1)
                xi = (eps * x + (1 - eps) * fake).requires_grad_(True)
                grad = torch.autograd.grad(D(xi).sum(), xi, create_graph=True)[0]
                d_loss = D(fake).mean() - D(x).mean() + 10 * ((grad.norm(dim=1) - 1) ** 2).mean()
            od.zero_grad()
            d_loss.backward()
            od.step()
        out = D(G(torch.randn(BS, Z)))
        g_loss = F.softplus(-out).mean() if kind == "GAN" else -out.mean()
        og.zero_grad()
        g_loss.backward()
        og.step()
        if step % 250 == 0:
            with torch.no_grad():
                s = G(torch.randn(2000, Z)).numpy()
            hist.append((step, *modes_stats(s)))
        if step in (500, 2000, STEPS):
            with torch.no_grad():
                snaps[step] = G(torch.randn(2000, Z)).numpy()
    return snaps, hist


if __name__ == "__main__":
    rows, runs = [], {}
    jobs = [(kind, seed) for kind in ("GAN", "WGAN-GP") for seed in range(3)]
    with Pool(len(jobs)) as pool:
        results = pool.map(train, jobs)
    for (kind, seed), (snaps, hist) in zip(jobs, results):
        runs[(kind, seed)] = (snaps, hist)
        m, q = hist[-1][1], hist[-1][2]
        min_modes = min(h[1] for h in hist[len(hist) // 2:])
        rows.append({"модель": kind, "seed": seed, "мод покрито (фінал, з 8)": m,
                     "мінімум мод у 2-й половині навчання": min_modes, "точок біля мод": q})
        T.log(f"{kind:8s} seed {seed}: мод {m}/8, якісних точок {q:.2f}, мінімум мод {min_modes}")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".3f")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for r, kind in enumerate(("GAN", "WGAN-GP")):
        snaps, _ = runs[(kind, 0)]
        for c, step in enumerate((500, 2000, STEPS)):
            ax = axes[r, c]
            rr = real(1000).numpy()
            ax.scatter(rr[:, 0], rr[:, 1], s=3, color=C.GREY, alpha=0.5)
            ax.scatter(snaps[step][:, 0], snaps[step][:, 1], s=3, color=C.BLUE if kind == "WGAN-GP" else C.ORANGE)
            m, q = modes_stats(snaps[step])
            ax.set_title(f"{kind}, крок {step}: мод {m}/8")
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_aspect("equal")
    T.save(fig, "samples")
    fig, ax = plt.subplots(figsize=(8, 4))
    for (kind, seed), (_, hist) in runs.items():
        h = np.array(hist)
        ax.plot(h[:, 0], h[:, 1], color=C.ORANGE if kind == "GAN" else C.BLUE, alpha=0.8,
                label=kind if seed == 0 else None)
    ax.set_xlabel("крок")
    ax.set_ylabel("покрито мод (з 8)")
    ax.set_title("Схлопування мод: 3 запуски кожної моделі")
    ax.legend()
    T.save(fig, "modes")
    T.close()
