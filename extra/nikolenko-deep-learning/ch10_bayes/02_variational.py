"""
Глава 10.3. Варіаційні наближення.
  (а) mean-field для корельованої 2D гаусіани p = N(0, Σ), ρ = 0.9: найкраще q(z) = q₁(z₁)·q₂(z₂)
      за KL(q || p) має дисперсії 1/Λ_ii (недооцінює невизначеність), а за KL(p || q) — Σ_ii (переоцінює «по осях»);
  (б) варіаційне виведення як оптимізація ELBO стохастичним градієнтом з трюком репараметризації
      (z = μ + σ·ε) — те саме, що робить VAE: апостеріорний розподіл для байєсівської логістичної регресії,
      порівняння з «точним» апостеріорним (обчисленим на сітці).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()


def ell(ax, cov, c, ls="-", label=None, mean=(0, 0)):
    w, v = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(mean, 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]), angle=ang, fc="none", ec=c, lw=2, ls=ls, label=label))


if __name__ == "__main__":
    rho = 0.9
    Sigma = np.array([[1, rho], [rho, 1]])
    Lam = np.linalg.inv(Sigma)
    q_rev = np.diag(1 / np.diag(Lam))    # argmin KL(q||p) у класі факторизованих
    q_fwd = np.diag(np.diag(Sigma))      # argmin KL(p||q)
    T.log(f"(а) ρ = {rho}: справжні дисперсії {np.diag(Sigma)}, mean-field KL(q||p): {np.diag(q_rev).round(3)}, "
          f"KL(p||q): {np.diag(q_fwd)}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    ell(a1, Sigma, C.INK, label="p(z) — справжній (±2σ)")
    ell(a1, q_rev, C.BLUE, "--", label="mean-field, min KL(q‖p)")
    ell(a1, q_fwd, C.ORANGE, ":", label="факторизоване, min KL(p‖q)")
    a1.set_xlim(-3, 3)
    a1.set_ylim(-3, 3)
    a1.set_aspect("equal")
    a1.set_title("Mean-field наближення корельованої гаусіани")
    a1.legend(fontsize=8, loc="upper left")

    # (б) Байєсівська логістична регресія з 2 параметрами, малий набір даних
    n = 30
    X = np.random.randn(n, 2)
    w_true = np.array([1.5, -1.0])
    y = (np.random.rand(n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
    g = np.linspace(-3, 5, 300)
    W1, W2 = np.meshgrid(g, g)
    Wg = np.stack([W1.ravel(), W2.ravel()], 1)
    logits = Wg @ X.T
    logpost = (y * logits - np.logaddexp(0, logits)).sum(1) - 0.5 * (Wg ** 2).sum(1)  # апріорне N(0, I)
    post = np.exp(logpost - logpost.max()).reshape(W1.shape)
    a2.contour(W1, W2, post, levels=6, colors=C.INK, linewidths=1)

    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    mu = torch.zeros(2, requires_grad=True)
    logsig = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([mu, logsig], lr=0.05)
    elbos = []
    for step in range(2000):
        eps = torch.randn(64, 2)
        w = mu + torch.exp(logsig) * eps                      # трюк репараметризації
        lg = w @ Xt.T
        loglik = (yt * lg - torch.nn.functional.softplus(lg)).sum(1)
        logprior = -0.5 * (w ** 2).sum(1)
        entropy = logsig.sum()                                # ентропія діагональної гаусіани (з точністю до const)
        elbo = (loglik + logprior).mean() + entropy
        opt.zero_grad()
        (-elbo).backward()
        opt.step()
        elbos.append(elbo.item())
    m, s = mu.detach().numpy(), np.exp(logsig.detach().numpy())
    pm = np.array([(post.ravel() * Wg[:, k]).sum() / post.sum() for k in range(2)])
    pstd = np.array([np.sqrt((post.ravel() * (Wg[:, k] - pm[k]) ** 2).sum() / post.sum()) for k in range(2)])
    T.log(f"(б) точне апостеріорне: середнє {pm.round(3)}, std {pstd.round(3)}; варіаційне: середнє {m.round(3)}, "
          f"std {s.round(3)}; середні збігаються, але діагональне q(w) не передає кореляцію між вагами")
    ell(a2, np.diag(s ** 2), C.BLUE, "--", label="варіаційне q(w) (±2σ)", mean=m)
    a2.plot(*w_true, "*", color=C.RED, ms=12, label="справжні ваги")
    a2.plot([], [], color=C.INK, label="точний апостеріорний p(w|D)")
    a2.set_xlim(-1.5, 4)
    a2.set_ylim(-3.5, 2)
    a2.set_aspect("equal")
    a2.set_title("Байєсівська логістична регресія: ELBO + репараметризація")
    a2.legend(fontsize=8, loc="lower left")
    T.save(fig, "variational")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(np.convolve(elbos, np.ones(50) / 50, "valid"), color=C.BLUE)
    ax.set_xlabel("крок")
    ax.set_ylabel("ELBO")
    ax.set_title("Зростання нижньої оцінки правдоподібності")
    T.save(fig, "elbo")
    T.close()
