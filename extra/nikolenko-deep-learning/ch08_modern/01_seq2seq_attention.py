"""
Глава 8.1. Моделі з увагою та encoder-decoder.
Encoder — двонаправлена GRU, decoder — GRU; варіант без уваги отримує лише останній стан кодувальника
(«пляшкове горло» фіксованої довжини), варіант з адитивною увагою Багданау на кожному кроці бачить зважену суму
всіх станів кодувальника: α_tj = softmax_j(vᵀ tanh(W·s_{t−1} + U·h_j)).
  1) обертання послідовності цифр довжиною 5…30 — точність залежно від довжини;
  2) нормалізація дат «12 марта 1987» / «12.03.1987» / «март 12, 1987» → «1987-03-12» з картою уваги.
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

T = C.Task(__file__)
C.seed_all()
torch.set_num_threads(1)  # невеликі рекурентні мережі: багатопотоковість лише сповільнює
H = 128
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]
MON_NOM = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь",
           "ноябрь", "декабрь"]


class Seq2Seq(nn.Module):
    def __init__(self, vin, vout, attention):
        super().__init__()
        self.attention = attention
        self.ein = nn.Embedding(vin, 32)
        self.eout = nn.Embedding(vout, 32)
        self.enc = nn.GRU(32, H, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * H, H)
        self.dec = nn.GRUCell(32 + (2 * H if attention else 0), H)
        self.W, self.U, self.v = nn.Linear(H, H, bias=False), nn.Linear(2 * H, H, bias=False), nn.Linear(H, 1, bias=False)
        self.out = nn.Linear(H + (2 * H if attention else 0), vout)

    def forward(self, x, y_in, mask):
        # pack_padded_sequence: інакше зворотний прохід GRU стартує з токенів доповнення, і короткі рядки
        # у навчальному батчі (доповнені до 30) кодуються інакше, ніж на тесті без доповнення
        lens = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.ein(x), lens, batch_first=True, enforce_sorted=False)
        hs, hn = self.enc(packed)
        hs, _ = nn.utils.rnn.pad_packed_sequence(hs, batch_first=True, total_length=x.shape[1])  # (B, L, 2H)
        last = torch.cat([hn[0], hn[1]], 1)                               # фінальні стани обох напрямків
        s = torch.tanh(self.bridge(last))
        Uh = self.U(hs)
        logits, alphas = [], []
        for t in range(y_in.shape[1]):
            e = self.eout(y_in[:, t])
            if self.attention:
                score = self.v(torch.tanh(self.W(s).unsqueeze(1) + Uh)).squeeze(2)
                score = score.masked_fill(~mask, -1e9)
                a = torch.softmax(score, 1)
                ctx = (a.unsqueeze(2) * hs).sum(1)
                s = self.dec(torch.cat([e, ctx], 1), s)
                logits.append(self.out(torch.cat([s, ctx], 1)))
                alphas.append(a)
            else:
                s = self.dec(e, s)
                logits.append(self.out(s))
        return torch.stack(logits, 1), (torch.stack(alphas, 1) if alphas else None)


class Task:
    def __init__(self, sample_fn, in_chars, out_chars):
        self.sample = sample_fn
        self.iv = {c: i + 1 for i, c in enumerate(in_chars)}      # 0 — доповнення
        self.ov = {c: i + 2 for i, c in enumerate(out_chars)}     # 0 — доповнення, 1 — <start>
        self.oi = {i: c for c, i in self.ov.items()}

    def batch(self, pairs):
        src, tgt = zip(*pairs)
        L, M = max(map(len, src)), max(map(len, tgt))
        x = torch.zeros(len(src), L, dtype=torch.long)
        y = torch.zeros(len(src), M, dtype=torch.long)
        for i, (s, t) in enumerate(pairs):
            x[i, :len(s)] = torch.tensor([self.iv[c] for c in s])
            y[i, :len(t)] = torch.tensor([self.ov[c] for c in t])
        y_in = torch.cat([torch.ones(len(src), 1, dtype=torch.long), y[:, :-1]], 1)
        return x, y_in, y, x > 0

    def decode(self, model, pairs):
        """Жадібне декодування: на вхід декодера подається його власний попередній вихід."""
        x, _, y, mask = self.batch(pairs)
        model.eval()
        with torch.no_grad():
            y_in = torch.ones(len(pairs), 1, dtype=torch.long)
            for _ in range(y.shape[1]):
                logits, att = model(x, y_in, mask)
                y_in = torch.cat([y_in, logits[:, -1:].argmax(2)], 1)
        model.train()
        pred = ["".join(self.oi.get(int(k), "") for k in row[1:]) for row in y_in]
        return pred, att


def train(task, attention, steps, rng):
    torch.manual_seed(0)
    m = Seq2Seq(len(task.iv) + 1, len(task.ov) + 2, attention)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    for _ in range(steps):
        x, y_in, y, mask = task.batch([task.sample(rng) for _ in range(64)])
        logits, _ = m(x, y_in, mask)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[2]), y.reshape(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m


def rand_date(rng):
    y, mo, d = int(rng.integers(1800, 2030)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
    fmt = rng.integers(4)
    src = [f"{d} {MONTHS[mo - 1]} {y}", f"{d:02d}.{mo:02d}.{y}", f"{MON_NOM[mo - 1]} {d}, {y}",
           f"{d} {MONTHS[mo - 1][:3]}. {y} г."][fmt]
    return src, f"{y}-{mo:02d}-{d:02d}"


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rev = Task(lambda r: (lambda s: (s, s[::-1]))("".join(r.choice(list("0123456789"), int(r.integers(5, 31))))),
               "0123456789", "0123456789")
    rows, models = [], {}
    for att in (False, True):
        t0 = time.time()
        models[att] = train(rev, att, 3000, rng)
        T.log(f"обертання, увага = {att}: навчання {time.time() - t0:.0f} с")
    for L in (5, 10, 15, 20, 25, 30):
        test = [("".join(rng.choice(list("0123456789"), L)),) * 1 for _ in range(300)]
        test = [(s[0], s[0][::-1]) for s in test]
        row = {"довжина": L}
        for att, m in models.items():
            pred, _ = rev.decode(m, test)
            row["без уваги" if not att else "з увагою"] = np.mean([p == t for p, (_, t) in zip(pred, test)])
            row[("без уваги" if not att else "з увагою") + " (посимвольно)"] = np.mean(
                [np.mean([a == b for a, b in zip(p, t)]) for p, (_, t) in zip(pred, test)])
        rows.append(row)
    df = pd.DataFrame(rows)
    T.table(df, "reversal", ".3f")
    T.log(df.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["довжина"], df["без уваги (посимвольно)"], "o--", color=C.ORANGE, label="без уваги, точність символів")
    ax.plot(df["довжина"], df["з увагою (посимвольно)"], "o-", color=C.BLUE, label="з увагою, точність символів")
    ax.plot(df["довжина"], df["без уваги"], "s:", color=C.ORANGE, alpha=0.7, label="без уваги, рядок цілком")
    ax.plot(df["довжина"], df["з увагою"], "s:", color=C.BLUE, alpha=0.7, label="з увагою, рядок цілком")
    ax.set_xlabel("довжина послідовності")
    ax.set_ylabel("точність")
    ax.set_title("Обертання послідовності: «пляшкове горло» без уваги")
    ax.legend(fontsize=8)
    T.save(fig, "reversal")

    dates = Task(rand_date, sorted(set("".join(MONTHS + MON_NOM) + "0123456789 .,г")), "0123456789-")
    dm = {}
    for att in (False, True):
        dm[att] = train(dates, att, 2500, rng)
        test = [rand_date(rng) for _ in range(1000)]
        pred, _ = dates.decode(dm[att], test)
        acc = np.mean([p == t for p, (_, t) in zip(pred, test)])
        T.log(f"дати, увага = {att}: точність {acc:.3f}")
    ex = ("17 сентября 1999", "1999-09-17")
    pred, att = dates.decode(dm[True], [ex])
    A = att[0].numpy()[:len(pred[0]), :len(ex[0])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.imshow(A, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ex[0])), list(ex[0]))
    ax.set_yticks(range(len(pred[0])), list(pred[0]))
    ax.set_xlabel("вхід (кодувальник)")
    ax.set_ylabel("вихід (декодер)")
    ax.set_title(f"Карта уваги: «{ex[0]}» → «{pred[0]}»")
    ax.grid(False)
    T.save(fig, "attention_map")
    T.close()
