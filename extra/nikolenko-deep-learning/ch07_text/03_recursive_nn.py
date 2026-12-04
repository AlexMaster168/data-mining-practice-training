"""
Глава 7.6. Рекурсивні нейронні мережі та синтаксичний розбір.
Рекурсивна мережа (TreeRNN, Socher et al.) обчислює представлення вузла дерева з представлень дітей:
  h = tanh(W·[h_left; h_right; e_op] + b).
Наочна задача з відомим «правильним» деревом розбору — арифметичні вирази з цифрами 0…9 і операціями
+, −, × за модулем 10: потрібно передбачити значення виразу (10 класів).
Порівнюємо TreeRNN (бачить структуру дерева) з LSTM, яка читає вираз як рядок у дужковому записі,
і перевіряємо узагальнення на глибші дерева, ніж у навчанні.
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
OPS = ["+", "-", "*"]
D = 64


def gen(depth, rng):
    """Випадкове дерево точної глибини depth: ('num', v) або (op, left, right)."""
    if depth == 0:
        return ("num", int(rng.integers(10)))
    d1 = depth - 1
    d2 = int(rng.integers(0, depth))
    l, r = (gen(d1, rng), gen(d2, rng)) if rng.random() < 0.5 else (gen(d2, rng), gen(d1, rng))
    return (OPS[rng.integers(3)], l, r)


def value(t):
    if t[0] == "num":
        return t[1]
    a, b = value(t[1]), value(t[2])
    return {"+": a + b, "-": a - b, "*": a * b}[t[0]] % 10


def to_str(t):
    return str(t[1]) if t[0] == "num" else f"({to_str(t[1])}{t[0]}{to_str(t[2])})"


VOCAB = {c: i for i, c in enumerate("0123456789+-*()")}


class TreeRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.num = nn.Embedding(10, D)
        self.op = nn.Embedding(3, D)
        self.comp = nn.Linear(3 * D, D)
        self.out = nn.Linear(D, 10)

    def encode(self, t):
        if t[0] == "num":
            return self.num.weight[t[1]]
        return torch.tanh(self.comp(torch.cat([self.encode(t[1]), self.encode(t[2]), self.op.weight[OPS.index(t[0])]])))

    def forward(self, trees):
        return self.out(torch.stack([self.encode(t) for t in trees]))


class SeqLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB) + 1, 32)
        self.lstm = nn.LSTM(32, D, batch_first=True)
        self.out = nn.Linear(D, 10)

    def forward(self, trees):
        s = [to_str(t) for t in trees]
        L = max(map(len, s))
        x = torch.full((len(s), L), len(VOCAB))
        for i, st in enumerate(s):
            x[i, :len(st)] = torch.tensor([VOCAB[c] for c in st])
        o, _ = self.lstm(self.emb(x))
        return self.out(o[torch.arange(len(s)), torch.tensor([len(q) - 1 for q in s])])


def accuracy(m, trees):
    with torch.no_grad():
        return (m(trees).argmax(1).numpy() == np.array([value(t) for t in trees])).mean()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    train_depths = [1, 2, 3]
    models = {"TreeRNN (структура дерева)": TreeRNN(), "LSTM (рядок у дужках)": SeqLSTM()}
    curves = {}
    for name, m in models.items():
        opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        curves[name] = []
        for step in range(1, 3001):
            batch = [gen(int(rng.choice(train_depths)), rng) for _ in range(64)]
            loss = nn.functional.cross_entropy(m(batch), torch.tensor([value(t) for t in batch]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 250 == 0:
                val = [gen(3, rng) for _ in range(500)]
                curves[name].append((step, accuracy(m, val)))
        T.log(f"{name}: точність на глибині 3 = {curves[name][-1][1]:.3f}")
    rows = []
    for depth in range(1, 7):
        test = [gen(depth, rng) for _ in range(1000)]
        rows.append({"глибина дерева": depth, **{n: accuracy(m, test) for n, m in models.items()},
                     "у навчанні": "так" if depth in train_depths else "ні"})
    df = pd.DataFrame(rows)
    T.table(df, "depth_generalization", ".3f")
    T.log(df.to_string(index=False))
    T.log(f"Випадкове вгадування: 0.1; приклад виразу глибини 3: {to_str(gen(3, rng))}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for (name, h), c in zip(curves.items(), (C.BLUE, C.ORANGE)):
        h = np.array(h)
        a1.plot(h[:, 0], h[:, 1], "o-", color=c, label=name, ms=4)
        a2.plot(df["глибина дерева"], df[name], "o-", color=c, label=name)
    a1.set_xlabel("крок навчання")
    a1.set_ylabel("точність (глибина 3)")
    a1.set_title("Навчання")
    a2.axvspan(0.5, 3.5, color=C.BLUE, alpha=0.07, label="глибини з навчання")
    a2.axhline(0.1, color=C.INK2, ls=":", label="вгадування")
    a2.set_xlabel("глибина дерева виразу")
    a2.set_title("Узагальнення на глибші вирази")
    for a in (a1, a2):
        a.legend(fontsize=8)
    T.save(fig, "results")
    T.close()
