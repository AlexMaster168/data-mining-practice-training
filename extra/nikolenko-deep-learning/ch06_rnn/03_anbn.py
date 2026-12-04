"""
Глава 6.5 (підсумок): «рекурентні мережі поки не справляються навіть з досить простими задачами:
наприклад, розпізнавати рядки виду aⁿbⁿ». Перевіряємо це твердження.
LSTM вчиться відрізняти правильні рядки aⁿbⁿ від «майже правильних» (aⁿbᵐ, m ≠ n, і перестановок),
на n ≤ 10. Потім тестуємо на n до 40: чи вивчила мережа правило (лічильник), чи лише запам'ятала довжини?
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
MAX_TRAIN_N = 10


def sample(n, rng):
    """Половина — правильні aⁿbⁿ, половина — негативні приклади, близькі до правильних."""
    if rng.random() < 0.5:
        return "a" * n + "b" * n, 1
    kind = rng.integers(3)
    if kind == 0:  # aⁿbᵐ з m = n ± 1…2
        m = max(1, n + rng.choice([-2, -1, 1, 2]))
        return "a" * n + "b" * m, 0
    if kind == 1:  # aᵐbⁿ
        m = max(1, n + rng.choice([-2, -1, 1, 2]))
        return "a" * m + "b" * n, 0
    s = list("a" * n + "b" * n)  # переставлені два сусідні символи на межі
    k = n - 1 if n > 1 else 0
    s[k], s[k + 1] = s[k + 1], s[k]
    return "".join(s), 0


def encode(strings):
    L = max(len(s) for s in strings)
    X = torch.zeros(len(strings), L, 3)
    lens = torch.tensor([len(s) for s in strings])
    for i, s in enumerate(strings):
        for t, ch in enumerate(s):
            X[i, t, 0 if ch == "a" else 1] = 1
        X[i, len(s):, 2] = 1  # «порожній» символ доповнення
    return X, lens


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 32, batch_first=True)
        self.out = nn.Linear(32, 1)

    def forward(self, X, lens):
        o, _ = self.lstm(X)
        return self.out(o[torch.arange(len(X)), lens - 1]).squeeze(1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for step in range(3000):
        batch = [sample(int(rng.integers(1, MAX_TRAIN_N + 1)), rng) for _ in range(64)]
        X, lens = encode([b[0] for b in batch])
        y = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        loss = nn.functional.binary_cross_entropy_with_logits(m(X, lens), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    rows = []
    for n in list(range(1, 41)):
        batch = [sample(n, rng) for _ in range(400)]
        X, lens = encode([b[0] for b in batch])
        with torch.no_grad():
            pred = (m(X, lens) > 0).numpy()
        y = np.array([b[1] for b in batch])
        rows.append({"n": n, "точність": np.mean(pred == y), "TPR (aⁿbⁿ визнано)": np.mean(pred[y == 1]),
                     "TNR (майже-правильні відкинуто)": np.mean(~pred[y == 0])})
    df = pd.DataFrame(rows)
    T.table(df[df.n.isin([1, 5, 10, 12, 15, 20, 30, 40])], "generalization", ".3f")
    T.log(df[df.n.isin([1, 5, 10, 12, 15, 20, 30, 40])].to_string(index=False))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axvspan(0.5, MAX_TRAIN_N + 0.5, color=C.BLUE, alpha=0.07, label=f"навчання: n ≤ {MAX_TRAIN_N}")
    ax.plot(df.n, df["точність"], "o-", color=C.BLUE, ms=4, label="точність")
    ax.plot(df.n, df["TPR (aⁿbⁿ визнано)"], "--", color=C.AQUA, label="визнано правильні aⁿbⁿ")
    ax.plot(df.n, df["TNR (майже-правильні відкинуто)"], "--", color=C.ORANGE, label="відкинуто негативні")
    ax.axhline(0.5, color=C.INK2, ls=":", lw=1)
    ax.set_xlabel("n")
    ax.set_ylabel("частка")
    ax.set_title("LSTM і мова aⁿbⁿ: узагальнення за межі довжин із навчання")
    ax.legend(fontsize=8)
    T.save(fig, "generalization")
    T.close()
