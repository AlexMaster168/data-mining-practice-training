"""
Глава 4.4–4.5. Метод моментів (Ньютон, Нестеров) та адаптивні варіанти градієнтного спуску — з нуля на NumPy.
Порівнюються SGD, Momentum, Nesterov, Adagrad, RMSprop, Adadelta, Adam на двох класичних функціях:
  * функція Розенброка (довгий вигнутий яр) — f(x, y) = (1 − x)² + 100·(y − x²)²;
  * погано обумовлена квадратична функція (κ = 50) з шумом у градієнті (як у стохастичному режимі).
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


class Opt:
    def __init__(self, kind, lr, **kw):
        self.kind, self.lr, self.kw = kind, lr, kw
        self.t, self.m, self.v, self.u = 0, 0.0, 0.0, 0.0

    def step(self, w, grad_fn):
        k, lr = self.kind, self.lr
        self.t += 1
        if k == "Nesterov":
            g = grad_fn(w - 0.9 * self.m)               # градієнт у точці «заглядання вперед»
            self.m = 0.9 * self.m + lr * g
            return w - self.m
        g = grad_fn(w)
        if k == "SGD":
            return w - lr * g
        if k == "Momentum":
            self.m = 0.9 * self.m + lr * g
            return w - self.m
        if k == "Adagrad":
            self.v = self.v + g ** 2
            return w - lr * g / (np.sqrt(self.v) + 1e-8)
        if k == "RMSprop":
            self.v = 0.9 * self.v + 0.1 * g ** 2
            return w - lr * g / (np.sqrt(self.v) + 1e-8)
        if k == "Adadelta":  # не потребує швидкості навчання: одиниці кроку узгоджуються самі
            self.v = 0.95 * self.v + 0.05 * g ** 2
            dx = -np.sqrt(self.u + 1e-6) / np.sqrt(self.v + 1e-6) * g
            self.u = 0.95 * self.u + 0.05 * dx ** 2
            return w + dx
        if k == "Adam":
            self.m = 0.9 * self.m + 0.1 * g
            self.v = 0.999 * self.v + 0.001 * g ** 2
            mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
            return w - lr * mh / (np.sqrt(vh) + 1e-8)
        raise ValueError(k)


def rosen(w):
    return (1 - w[0]) ** 2 + 100 * (w[1] - w[0] ** 2) ** 2


def rosen_grad(w):
    return np.array([-2 * (1 - w[0]) - 400 * w[0] * (w[1] - w[0] ** 2), 200 * (w[1] - w[0] ** 2)])


# Для чесного порівняння кожному оптимізатору підбирається найкраща η із сітки (за f після 3000 кроків)
GRID = {"SGD": [5e-4, 1e-3, 2e-3, 3e-3, 4e-3, 6e-3],
        "Momentum": [1e-4, 3e-4, 6e-4, 1e-3, 1.5e-3, 2e-3, 3e-3],
        "Nesterov": [1e-4, 3e-4, 6e-4, 1e-3, 1.5e-3, 2e-3, 3e-3],
        "Adagrad": [0.1, 0.3, 0.5, 1.0, 2.0],
        "RMSprop": [1e-3, 3e-3, 1e-2, 3e-2],
        "Adadelta": [None],
        "Adam": [0.01, 0.02, 0.05, 0.1]}


def run(name, lr, w0, steps):
    o = Opt(name, lr)
    w = w0.copy()
    path = [w.copy()]
    for _ in range(steps):
        w = o.step(w, rosen_grad)
        if not np.all(np.isfinite(w)) or np.abs(w).max() > 1e6:
            return None
        path.append(w.copy())
    return np.array(path)


if __name__ == "__main__":
    w0 = np.array([-1.5, 2.0])
    steps = 3000
    paths, rows = {}, []
    for name, grid in GRID.items():
        cands = [(lr, run(name, lr, w0, steps)) for lr in grid]
        cands = [(lr, p) for lr, p in cands if p is not None]
        lr, path = min(cands, key=lambda c: rosen(c[1][-1]))
        w = path[-1]
        paths[name] = path
        f = np.array([rosen(p) for p in path])
        rows.append({"оптимізатор": name, "найкраща η із сітки": lr if lr else "—", "f після 3000 кроків": f[-1],
                     "відстань до (1,1)": np.linalg.norm(w - 1),
                     "кроків до f < 1e-3": int(np.argmax(f < 1e-3)) if (f < 1e-3).any() else "не досягнуто"})
    df = pd.DataFrame(rows)
    T.table(df, "rosenbrock", ".3g")
    T.log(df.to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    gx, gy = np.meshgrid(np.linspace(-2, 2, 400), np.linspace(-1, 3, 400))
    a1.contour(gx, gy, (1 - gx) ** 2 + 100 * (gy - gx ** 2) ** 2, levels=np.geomspace(0.1, 2500, 18),
               colors=C.GREY, linewidths=0.6)
    for (name, p), c in zip(paths.items(), C.PALETTE):
        a1.plot(p[:, 0], p[:, 1], color=c, lw=1.3, label=name)
        f = np.array([rosen(q) for q in p])
        a2.semilogy(f + 1e-16, color=c, label=name)
    a1.plot(1, 1, "*", color=C.INK, ms=14)
    a1.plot(*w0, "o", color=C.INK)
    a1.set_title("Траєкторії на функції Розенброка (мінімум ★ у (1, 1))")
    a1.legend(fontsize=8)
    a2.set_xlabel("крок")
    a2.set_ylabel("f(w)")
    a2.set_title("Значення функції")
    a2.legend(fontsize=8)
    T.save(fig, "rosenbrock")

    # Квадратична функція κ = 50 зі стохастичним шумом градієнта
    A = np.diag([1.0, 50.0])
    rng = np.random.default_rng(1)
    noisy = lambda w: A @ w + rng.normal(0, 1.0, 2)  # noqa: E731
    lrs = {"SGD": 0.02, "Momentum": 0.002, "Nesterov": 0.002, "Adagrad": 0.5, "RMSprop": 0.02,
           "Adadelta": None, "Adam": 0.05}
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    rows = []
    for (name, lr), c in zip(lrs.items(), C.PALETTE):
        o = Opt(name, lr)
        w = np.array([5.0, 1.0])
        fs = []
        for _ in range(1500):
            w = o.step(w, noisy)
            fs.append(0.5 * w @ A @ w)
        ax.semilogy(np.convolve(fs, np.ones(25) / 25, "valid"), color=c, label=name)
        rows.append({"оптимізатор": name, "середнє f на останніх 300 кроках": np.mean(fs[-300:])})
    ax.set_xlabel("крок")
    ax.set_ylabel("f(w) (згладжено)")
    ax.set_title("Яр із κ = 50 і шумним градієнтом")
    ax.legend(fontsize=8, ncol=2)
    T.save(fig, "noisy_quadratic")
    T.table(pd.DataFrame(rows), "noisy_quadratic", ".3g")
    T.close()
