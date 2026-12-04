"""
Глава 3.3. Сучасні перцептрони — функції активації та їхні похідні.
Ключове для навчання — похідна: де вона ≈ 0 (насичення σ і tanh), градієнт «не проходить».
Добуток похідних по шарах показує, чому глибокі мережі з сигмоїдами погано навчаються (затухання градієнта).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
ACT = {
    "sigmoid": (sig, lambda x: sig(x) * (1 - sig(x))),
    "tanh": (np.tanh, lambda x: 1 - np.tanh(x) ** 2),
    "ReLU": (lambda x: np.maximum(0, x), lambda x: (x > 0).astype(float)),
    "Leaky ReLU (0.1)": (lambda x: np.where(x > 0, x, 0.1 * x), lambda x: np.where(x > 0, 1, 0.1)),
    "ELU": (lambda x: np.where(x > 0, x, np.exp(x) - 1), lambda x: np.where(x > 0, 1, np.exp(x))),
    "softplus": (lambda x: np.log1p(np.exp(x)), sig),
    "Swish x·σ(x)": (lambda x: x * sig(x), lambda x: sig(x) + x * sig(x) * (1 - sig(x))),
}

if __name__ == "__main__":
    x = np.linspace(-5, 5, 500)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for (name, (f, df)), c in zip(ACT.items(), C.PALETTE):
        a1.plot(x, f(x), color=c, label=name)
        a2.plot(x, df(x), color=c, label=name)
    a1.set_ylim(-1.5, 4)
    a1.set_title("Функції активації")
    a2.set_title("Похідні: де ≈ 0, там градієнт зникає")
    for a in (a1, a2):
        a.legend(fontsize=8)
        a.set_xlabel("x")
    T.save(fig, "activations")

    # Добуток похідних по L шарам на випадкових пре-активаціях N(0, 1)
    z = np.random.randn(10000, 30)
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, (f, df)), c in zip(ACT.items(), C.PALETTE):
        prod = np.cumprod(df(z), axis=1).mean(0)
        ax.semilogy(range(1, 31), prod + 1e-30, color=c, label=name)
        rows.append({"активація": name, "max похідної": float(df(x).max()), "добуток через 10 шарів": prod[9],
                     "через 30 шарів": prod[29]})
    ax.set_xlabel("кількість шарів L")
    ax.set_ylabel("середній ∏ f'(z_l)")
    ax.set_title("Як множник градієнта зменшується з глибиною")
    ax.legend(fontsize=8)
    T.save(fig, "derivative_product")
    df = pd.DataFrame(rows)
    T.table(df, "derivative_product", ".3g")
    T.log(df.to_string(index=False))
    T.close()
