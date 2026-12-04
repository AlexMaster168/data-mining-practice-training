"""
Глава 2.5. Граф обчислень і диференціювання на ньому (зворотний режим автодиференціювання).
Мінімальний «рушій» autograd на NumPy-скалярах: кожен вузол графа пам'ятає батьків і локальні похідні;
backward() обходить граф у зворотному топологічному порядку і застосовує правило ланцюжка.
  * приклад f(x, y) = (x + y)·sigmoid(x·y) — граф обчислень і градієнти;
  * перевірка градієнтів скінченними різницями;
  * навчання логістичного нейрона цим «рушієм».
"""
import sys
from math import exp, log
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()
sys.setrecursionlimit(20000)  # граф функції втрат по всій вибірці глибокий


class Value:
    _ids = 0

    def __init__(self, data, parents=(), op="", label=""):
        self.data, self.grad = float(data), 0.0
        self.parents, self.op, self.label = parents, op, label
        self._backward = lambda: None
        Value._ids += 1
        self.id = Value._ids

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data + o.data, (self, o), "+")

        def bw():
            self.grad += out.grad
            o.grad += out.grad
        out._backward = bw
        return out

    __radd__ = __add__

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data * o.data, (self, o), "×")

        def bw():
            self.grad += o.data * out.grad
            o.grad += self.data * out.grad
        out._backward = bw
        return out

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def sigmoid(self):
        s = 1 / (1 + exp(-self.data))
        out = Value(s, (self,), "σ")

        def bw():
            self.grad += s * (1 - s) * out.grad
        out._backward = bw
        return out

    def log(self):
        out = Value(log(self.data), (self,), "log")

        def bw():
            self.grad += out.grad / self.data
        out._backward = bw
        return out

    def backward(self):
        order, seen = [], set()

        def topo(v):
            if v.id not in seen:
                seen.add(v.id)
                for p in v.parents:
                    topo(p)
                order.append(v)
        topo(self)
        for v in order:
            v.grad = 0.0
        self.grad = 1.0
        for v in reversed(order):
            v._backward()
        return order


def f(x, y):
    return (x + y) * (x * y).sigmoid()


def draw_graph(ax, order):
    depth = {}
    for v in order:
        depth[v.id] = 0 if not v.parents else 1 + max(depth[p.id] for p in v.parents)
    cols = {}
    pos = {}
    for v in order:
        d = depth[v.id]
        cols[d] = cols.get(d, 0) + 1
        pos[v.id] = (d, -cols[d])
    for v in order:
        for p in v.parents:
            ax.annotate("", xy=pos[v.id], xytext=pos[p.id],
                        arrowprops=dict(arrowstyle="-|>", color=C.INK2, lw=1.2, shrinkA=28, shrinkB=28,
                                        connectionstyle="arc3,rad=0.25"))
    for v in order:
        name = v.label or v.op or "const"
        ax.text(*pos[v.id], f"{name}\nval={v.data:.3f}\ngrad={v.grad:.3f}", ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="#eef5fe" if v.parents else "#fff4ec", ec=C.BLUE if v.parents else C.ORANGE))
    ax.set_xlim(-0.6, max(depth.values()) + 0.6)
    ax.set_ylim(min(p[1] for p in pos.values()) - 0.7, -0.3)
    ax.axis("off")


if __name__ == "__main__":
    x, y = Value(1.5, label="x"), Value(-0.5, label="y")
    out = f(x, y)
    order = out.backward()
    eps = 1e-6
    num_x = (f(Value(1.5 + eps), Value(-0.5)).data - f(Value(1.5 - eps), Value(-0.5)).data) / (2 * eps)
    num_y = (f(Value(1.5), Value(-0.5 + eps)).data - f(Value(1.5), Value(-0.5 - eps)).data) / (2 * eps)
    T.log(f"f(1.5, −0.5) = {out.data:.6f}")
    T.log(f"∂f/∂x: autodiff = {x.grad:.8f}, скінченні різниці = {num_x:.8f}")
    T.log(f"∂f/∂y: autodiff = {y.grad:.8f}, скінченні різниці = {num_y:.8f}")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    draw_graph(ax, order)
    ax.set_title("Граф обчислень f(x, y) = (x + y)·σ(x·y): значення (прямий прохід) і градієнти (зворотний)")
    T.save(fig, "graph")

    # Перевірка на випадкових точках
    rows = []
    for _ in range(5):
        a, b = np.random.randn(2) * 2
        xv, yv = Value(a), Value(b)
        f(xv, yv).backward()
        nx = (f(Value(a + eps), Value(b)).data - f(Value(a - eps), Value(b)).data) / (2 * eps)
        rows.append({"x": a, "y": b, "∂f/∂x autodiff": xv.grad, "∂f/∂x числово": nx, "|різниця|": abs(xv.grad - nx)})
    T.table(pd.DataFrame(rows), "gradcheck", ".3e")

    # Навчання логістичного нейрона на «рушії»
    n = 120
    Xd = np.random.randn(n, 2) + np.array([[1.5, 1.5]]) * np.repeat([[1], [-1]], n // 2, axis=0)
    yd = np.repeat([1, 0], n // 2)
    w1, w2, b = Value(0.1), Value(-0.1), Value(0.0)
    losses = []
    for epoch in range(60):
        loss = Value(0.0)
        for (a, c), t in zip(Xd, yd):
            p = (w1 * a + w2 * c + b).sigmoid()
            loss = loss + (-(p.log() if t else (1 - p).log()))
        loss = loss * (1 / n)
        loss.backward()
        for v in (w1, w2, b):
            v.data -= 0.5 * v.grad
        losses.append(loss.data)
    acc = np.mean([(1 / (1 + exp(-(w1.data * a + w2.data * c + b.data))) > 0.5) == t for (a, c), t in zip(Xd, yd)])
    T.log(f"Логістичний нейрон на власному autodiff: loss {losses[0]:.3f} → {losses[-1]:.3f}, точність {acc:.3f}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(losses, color=C.BLUE)
    a1.set_xlabel("епоха")
    a1.set_ylabel("перехресна ентропія")
    a1.set_title("Навчання нейрона через граф обчислень")
    a2.scatter(Xd[:, 0], Xd[:, 1], c=[C.BLUE if t else C.ORANGE for t in yd], s=20)
    g = np.linspace(-4, 4, 10)
    a2.plot(g, -(w1.data * g + b.data) / w2.data, color=C.INK, lw=1.5, label="межа рішень")
    a2.set_ylim(-4, 4)
    a2.set_title(f"Межа рішень, точність {acc:.2f}")
    a2.legend()
    T.save(fig, "neuron_training")
    T.close()
