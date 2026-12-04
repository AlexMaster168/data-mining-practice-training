"""
Глава 6.5. SCRN там, де її порівнює книга: мовне моделювання на рівні слів (Mikolov et al., 2014, [305]).
Книга: «SCRN добиваються тих самих результатів, що LSTM, з таким самим числом рекурентних нейронів,
але параметрів у них у чотири рази менше»; приклад архітектури — 100 повнозв'язних нейронів і 40 нейронів контексту.
Порівнюємо на корпусі класичної прози (словник 10 000 слів, інші — <unk>; валідація — окремі твори):
  * SRN — проста рекурентна мережа (Елмана) зі 100 нейронами, tanh;
  * SCRN — 100 звичайних нейронів + 40 «повільних» нейронів контексту (α = 0.95);
  * LSTM — 100 нейронів.
Метрика — перплексія на валідації exp(середня перехресна ентропія).
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch07_text"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import text_utils as TU  # noqa: E402

T = C.Task(__file__)
V, SEQ, BS, HID, CTX, EMB, STEPS = 10000, 32, 32, 100, 40, 64, 8000
VV = V + 1  # + <unk>


class SCRN(nn.Module):
    """c_t = (1 − α)·A·x_t + α·c_{t−1};  s_t = σ(P·c_t + U·x_t + W·s_{t−1});  y_t = softmax(V·s_t + B·c_t)."""

    def __init__(self, alpha=0.95):
        super().__init__()
        self.alpha = alpha
        self.emb = nn.Embedding(VV, EMB)
        self.A = nn.Linear(EMB, CTX, bias=False)
        self.P = nn.Linear(CTX, HID)
        self.U = nn.Linear(EMB, HID, bias=False)
        self.W = nn.Linear(HID, HID, bias=False)
        self.out = nn.Linear(HID + CTX, VV)

    def forward(self, x):
        e = self.emb(x)
        c, s = e.new_zeros(len(x), CTX), e.new_zeros(len(x), HID)
        Ae, Ue, outs = self.A(e), self.U(e), []
        for t in range(x.shape[1]):
            c = (1 - self.alpha) * Ae[:, t] + self.alpha * c
            s = torch.sigmoid(self.P(c) + Ue[:, t] + self.W(s))
            outs.append(torch.cat([s, c], 1))
        return self.out(torch.stack(outs, 1))


class Standard(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb = nn.Embedding(VV, EMB)
        self.rnn = nn.LSTM(EMB, HID, batch_first=True) if kind == "LSTM" else \
            nn.RNN(EMB, HID, batch_first=True, nonlinearity="tanh")
        self.out = nn.Linear(HID, VV)

    def forward(self, x):
        return self.out(self.rnn(self.emb(x))[0])


def data():
    docs = TU.corpus()[0]
    order = np.random.default_rng(0).permutation(len(docs))
    nva = max(1, len(docs) // 20)

    def cat(ids):
        return torch.from_numpy(np.minimum(np.concatenate([docs[k] for k in ids]), V))
    return cat(order[nva:]), cat(order[:nva])


def perplexity(m, va):
    m.eval()
    idx = torch.arange(0, len(va) - SEQ - 1, SEQ)[:1500]
    tot = 0.0
    with torch.no_grad():
        for k in range(0, len(idx), 250):
            b = idx[k:k + 250]
            x = torch.stack([va[i:i + SEQ] for i in b])
            y = torch.stack([va[i + 1:i + SEQ + 1] for i in b])
            tot += nn.functional.cross_entropy(m(x).reshape(-1, VV), y.reshape(-1), reduction="sum").item()
    m.train()
    return float(np.exp(tot / (len(idx) * SEQ)))


def train(kind):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tr, va = data()
    m = SCRN() if kind == "SCRN" else Standard(kind)
    rec = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(("emb", "out")))
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    hist, t0 = [], time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(tr) - SEQ - 1, (BS,))
        x = torch.stack([tr[i:i + SEQ] for i in idx])
        y = torch.stack([tr[i + 1:i + SEQ + 1] for i in idx])
        loss = nn.functional.cross_entropy(m(x).reshape(-1, VV), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            hist.append((step, perplexity(m, va)))
    return kind, rec, hist, time.time() - t0, len(tr), len(va)


if __name__ == "__main__":
    kinds = ("SRN", "SCRN", "LSTM")
    with Pool(len(kinds)) as pool:
        results = pool.map(train, kinds)
    T.log(f"Корпус: {results[0][4]:,} слів у навчальній частині, {results[0][5]:,} у валідаційній; "
          f"словник {V:,} + <unk>")
    rows = []
    for kind, rec, hist, sec, _, _ in results:
        rows.append({"модель": kind, "рекурентних нейронів": HID + (CTX if kind == "SCRN" else 0),
                     "рекурентних параметрів": rec, "перплексія (валідація)": hist[-1][1],
                     "найкраща перплексія": min(p for _, p in hist)})
        T.log(f"{kind:5s}: рекурентних параметрів {rec:,}, перплексія {hist[-1][1]:.1f} ({sec:.0f} с)")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".1f")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.6, 1]})
    colors = {"SRN": C.ORANGE, "SCRN": C.VIOLET, "LSTM": C.BLUE}
    for kind, _, hist, _, _, _ in results:
        h = np.array(hist)
        a1.plot(h[:, 0], h[:, 1], "o-", ms=3, color=colors[kind], label=kind)
    a1.set_xlabel("крок навчання")
    a1.set_ylabel("перплексія на валідації")
    a1.set_title("Мовна модель на рівні слів (менше — краще)")
    a1.legend()
    a2.bar(df["модель"], df["рекурентних параметрів"], color=[colors[k] for k in df["модель"]])
    a2.set_title("Рекурентні параметри (без embedding і softmax)")
    a2.grid(axis="x", visible=False)
    T.save(fig, "perplexity")
    T.close()
