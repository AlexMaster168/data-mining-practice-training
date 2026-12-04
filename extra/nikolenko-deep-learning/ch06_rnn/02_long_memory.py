"""
Глава 6.3–6.5. LSTM, GRU, SCRN — довга пам'ять у рекурентних мережах.
Класична «задача додавання» (Хохрайтер і Шмідхубер, 1997): послідовність довжини T з двох каналів —
випадкові числа з [0, 1] і маркер, що вказує два елементи; відповідь — сума двох позначених чисел.
Тривіальний розв'язок «завжди 1» дає MSE ≈ 0.167; щоб зробити краще, мережа мусить пам'ятати значення
через десятки кроків.
SCRN (Structurally Constrained Recurrent Network, Mikolov et al., 2014) реалізовано вручну:
  s_t = (1 − α)·B·x_t + α·s_{t−1}  (повільний «контекстний» стан, α = 0.95),
  h_t = σ(P·s_t + A·x_t + R·h_{t−1}),  y = U·h_T + V·s_T.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
HID, STEPS, BS = 64, 2500, 64


def adding_batch(n, length):
    vals = torch.rand(n, length)
    mark = torch.zeros(n, length)
    i = torch.randint(0, length // 2, (n,))
    j = torch.randint(length // 2, length, (n,))
    mark[torch.arange(n), i] = 1
    mark[torch.arange(n), j] = 1
    y = vals[torch.arange(n), i] + vals[torch.arange(n), j]
    return torch.stack([vals, mark], 2), y


class SCRN(nn.Module):
    def __init__(self, inp, hid, ctx=16, alpha=0.95):
        super().__init__()
        self.alpha, self.ctx, self.hid = alpha, ctx, hid
        self.B = nn.Linear(inp, ctx, bias=False)
        self.P = nn.Linear(ctx, hid)
        self.A = nn.Linear(inp, hid, bias=False)
        self.R = nn.Linear(hid, hid, bias=False)
        self.out = nn.Linear(hid + ctx, 1)

    def forward(self, x):
        n = x.shape[0]
        s, h = x.new_zeros(n, self.ctx), x.new_zeros(n, self.hid)
        for t in range(x.shape[1]):
            s = (1 - self.alpha) * self.B(x[:, t]) + self.alpha * s
            h = torch.sigmoid(self.P(s) + self.A(x[:, t]) + self.R(h))
        return self.out(torch.cat([h, s], 1)).squeeze(1)


class Recurrent(nn.Module):
    def __init__(self, cls):
        super().__init__()
        self.rnn = cls(2, HID, batch_first=True)
        self.out = nn.Linear(HID, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.out(o[:, -1]).squeeze(1)


def train(model, length):
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    Xv, yv = adding_batch(1000, length)
    hist = []
    for step in range(1, STEPS + 1):
        x, y = adding_batch(BS, length)
        loss = nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                hist.append((step, nn.functional.mse_loss(model(Xv), yv).item()))
    return hist


if __name__ == "__main__":
    rows, curves = [], {}
    for length in (30, 80):
        for name, make in (("RNN", lambda: Recurrent(nn.RNN)), ("GRU", lambda: Recurrent(nn.GRU)),
                           ("LSTM", lambda: Recurrent(nn.LSTM)), ("SCRN", lambda: SCRN(2, HID))):
            torch.manual_seed(0)
            m = make()
            t0 = time.time()
            h = train(m, length)
            curves[(length, name)] = h
            rows.append({"довжина T": length, "модель": name, "параметрів": U.count_params(m),
                         "MSE (валідація)": h[-1][1], "розв'язано (MSE < 0.01)": "так" if h[-1][1] < 0.01 else "ні"})
            T.log(f"T = {length:3d} {name:5s}: MSE {h[-1][1]:.4f} ({time.time() - t0:.0f} с)")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, length in zip(axes, (30, 80)):
        for name, c in zip(("RNN", "GRU", "LSTM", "SCRN"), (C.ORANGE, C.AQUA, C.BLUE, C.VIOLET)):
            h = np.array(curves[(length, name)])
            ax.semilogy(h[:, 0], h[:, 1], color=c, label=name)
        ax.axhline(1 / 6, color=C.INK2, ls=":", label="«завжди 1»: MSE ≈ 0.167")
        ax.set_title(f"Задача додавання, T = {length}")
        ax.set_xlabel("крок навчання")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("MSE на валідації")
    T.save(fig, "adding_problem")
    T.close()
