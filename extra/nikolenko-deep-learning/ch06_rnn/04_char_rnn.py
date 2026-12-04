"""
Глава 6.6. Приклад: породжуємо текст символ за символом (мовне моделювання).
Двошарова LSTM (256) на віршах О. С. Пушкіна (~480 тис. символів), послідовності по 128 символів.
  * крива навчання в бітах на символ (train / validation);
  * зразки тексту на різних етапах навчання;
  * вплив температури семплювання τ: p ∝ exp(logit / τ).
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
SEQ, BS, STEPS, HID = 128, 64, 4000, 256


class CharLSTM(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 64)
        self.lstm = nn.LSTM(64, HID, num_layers=2, batch_first=True, dropout=0.2)
        self.out = nn.Linear(HID, V)

    def forward(self, x, state=None):
        o, state = self.lstm(self.emb(x), state)
        return self.out(o), state


def generate(m, stoi, itos, prefix, n=400, temp=0.7):
    m.eval()
    x = torch.tensor([[stoi[c] for c in prefix]])
    out, state = m(x)
    res = list(prefix)
    with torch.no_grad():
        for _ in range(n):
            p = torch.softmax(out[0, -1] / temp, 0)
            c = torch.multinomial(p, 1).item()
            res.append(itos[c])
            out, state = m(torch.tensor([[c]]), state)
    m.train()
    return "".join(res)


if __name__ == "__main__":
    text = C.pushkin_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text])
    split = int(0.95 * len(data))
    tr, va = data[:split], data[split:]
    T.log(f"Корпус: {len(text):,} символів, словник {len(chars)} символів")
    m = CharLSTM(len(chars))
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    hist, samples = [], {}
    t0 = time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(tr) - SEQ - 1, (BS,))
        x = torch.stack([tr[i:i + SEQ] for i in idx])
        y = torch.stack([tr[i + 1:i + SEQ + 1] for i in idx])
        logits, _ = m(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            m.eval()
            with torch.no_grad():
                vidx = torch.arange(0, len(va) - SEQ - 1, SEQ)[:150]
                vx = torch.stack([va[i:i + SEQ] for i in vidx])
                vy = torch.stack([va[i + 1:i + SEQ + 1] for i in vidx])
                vl = nn.functional.cross_entropy(m(vx)[0].reshape(-1, len(chars)), vy.reshape(-1)).item()
            m.train()
            hist.append((step, loss.item() / np.log(2), vl / np.log(2)))
            T.log(f"  крок {step}: train {hist[-1][1]:.3f} біт/символ, val {hist[-1][2]:.3f} ({time.time() - t0:.0f} с)")
        if step in (200, 1000, STEPS):
            samples[step] = generate(m, stoi, itos, "Я помню чудное мгновенье", 250, 0.7)
    for step, s in samples.items():
        T.log(f"\n--- після {step} кроків (τ = 0.7) ---\n{s}")
    temps = {}
    for tau in (0.3, 0.7, 1.0, 1.5):
        temps[tau] = generate(m, stoi, itos, "Мой дядя самых честных правил", 300, tau)
        T.log(f"\n--- температура τ = {tau} ---\n{temps[tau]}")
    (T.res / f"{T.name}_samples.md").write_text(
        "\n\n".join([f"### Після {k} кроків (τ = 0.7)\n\n```\n{v}\n```" for k, v in samples.items()] +
                    [f"### Температура τ = {k}\n\n```\n{v}\n```" for k, v in temps.items()]), encoding="utf-8")
    h = np.array(hist)
    T.table(pd.DataFrame(h, columns=["крок", "train, біт/символ", "val, біт/символ"]), "curve", ".3f")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(h[:, 0], h[:, 1], color=C.BLUE, label="train (батч)")
    ax.plot(h[:, 0], h[:, 2], color=C.ORANGE, label="validation")
    ax.set_xlabel("крок")
    ax.set_ylabel("біт на символ")
    ax.set_title("Посимвольна LSTM на віршах Пушкіна")
    ax.legend()
    T.save(fig, "curve")
    torch.save(m.state_dict(), C.DATA / "char_lstm_pushkin.pt")
    T.close()
