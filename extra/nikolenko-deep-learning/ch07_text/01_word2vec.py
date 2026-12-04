"""
Глава 7.2–7.3. Розподілені представлення слів — word2vec (skip-gram з негативним семплюванням, SGNS),
російськомовний word2vec на практиці.
Книга радить gensim; тут модель реалізовано власноруч на PyTorch, щоб було видно всі деталі:
  * субсемплювання частих слів: P(відкинути w) = 1 − √(t / f(w)), t = 1e-4;
  * динамічне вікно (розмір 1…5), негативні приклади з розподілу unigram^0.75;
  * ціль: log σ(u_c·v_w) + Σ_k log σ(−u_k·v_w).
Корпус — російська класична проза (~1.5 млн слів).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
import common as C  # noqa: E402
import text_utils as TU  # noqa: E402

T = C.Task(__file__)
C.seed_all()
DIM, WINDOW, NEG, EPOCHS, BS = 100, 5, 5, 4, 4096


def make_pairs(docs, freq, rng):
    keep_p = np.minimum(1.0, np.sqrt(1e-4 / (freq / freq.sum())))
    centers, contexts = [], []
    for d in docs:
        d = d[rng.random(len(d)) < keep_p[d]]
        n = len(d)
        if n < 2:
            continue
        win = rng.integers(1, WINDOW + 1, n)
        for off in range(1, WINDOW + 1):
            m = win[:n - off] >= off
            centers += [d[:n - off][m], d[off:][m[:len(d[off:])]]]
            contexts += [d[off:][m], d[:n - off][m]]
    return np.concatenate(centers), np.concatenate(contexts)


class SGNS(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.v = nn.Embedding(V, DIM)   # «вхідні» вектори слів (їх і використовуємо)
        self.u = nn.Embedding(V, DIM)   # «вихідні» вектори контекстів
        nn.init.uniform_(self.v.weight, -0.5 / DIM, 0.5 / DIM)
        nn.init.zeros_(self.u.weight)

    def forward(self, w, c, neg):
        vw = self.v(w)
        pos = nn.functional.logsigmoid((self.u(c) * vw).sum(1))
        negs = nn.functional.logsigmoid(-(self.u(neg) @ vw.unsqueeze(2)).squeeze(2)).sum(1)
        return -(pos + negs).mean()


if __name__ == "__main__":
    docs, authors, w2i, vocab, freq = TU.corpus()
    T.log(f"Корпус: {len(docs)} текстів, {sum(len(d) for d in docs):,} слів, словник {len(vocab):,}")
    rng = np.random.default_rng(0)
    noise = torch.tensor(freq ** 0.75 / (freq ** 0.75).sum(), dtype=torch.float32)
    model = SGNS(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses, t0 = [], time.time()
    for ep in range(EPOCHS):
        cw, cc = make_pairs(docs, freq, rng)
        perm = rng.permutation(len(cw))
        cw, cc = torch.from_numpy(cw[perm]), torch.from_numpy(cc[perm])
        ep_loss = []
        for i in range(0, len(cw), BS):
            w, c = cw[i:i + BS], cc[i:i + BS]
            neg = torch.multinomial(noise, len(w) * NEG, replacement=True).view(len(w), NEG)
            loss = model(w, c, neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss.append(loss.item())
        losses += ep_loss
        T.log(f"  епоха {ep + 1}: пар {len(cw):,}, loss {np.mean(ep_loss):.4f} ({time.time() - t0:.0f} с)")
    E = model.v.weight.detach().numpy()
    np.savez_compressed(C.DATA / "w2v_classic.npz", E=E, vocab=np.array(vocab))

    rows = []
    for w in TU.PROBES:
        nb = TU.neighbors(E, w2i, vocab, w, 8)
        rows.append({"слово": w, "найближчі за косинусом": ", ".join(f"{x} ({s:.2f})" for x, s in nb)})
        T.log(f"{w}: " + ", ".join(x for x, _ in nb))
    T.table(pd.DataFrame(rows), "neighbors")
    rows, hits = [], 0
    for a, b, c, d in TU.ANALOGIES:
        top = TU.analogy(E, w2i, vocab, a, b, c, 5)
        ok = d in top[:5]
        hits += ok
        rows.append({"аналогія": f"{a} : {b} = {c} : ?", "очікується": d, "топ-5": ", ".join(top),
                     "у топ-5": "так" if ok else "ні"})
    T.table(pd.DataFrame(rows), "analogies")
    T.log(f"Аналогії: {hits} з {len(TU.ANALOGIES)} у топ-5")
    auc, r, u = TU.similarity_auc(E, w2i)
    T.log(f"Схожість: AUC(близькі > далекі) = {auc:.3f}; середній cos близьких {r:.3f}, далеких {u:.3f}")

    groups = {"родина": ["отец", "мать", "сын", "дочь", "брат", "сестра", "муж", "жена"],
              "тварини": ["лошадь", "собака", "кошка", "волк", "корова", "птица"],
              "кольори": ["красный", "белый", "черный", "зеленый", "синий", "желтый"],
              "час": ["утро", "вечер", "ночь", "день", "зима", "лето", "весна", "осень"],
              "мовлення": ["сказал", "ответил", "спросил", "закричал", "прошептал"],
              "титули": ["князь", "граф", "барин", "генерал", "царь", "офицер"]}
    words = [(w, g) for g, ws in groups.items() for w in ws if w in w2i]
    P = PCA(2).fit_transform(E[[w2i[w] for w, _ in words]])
    fig, ax = plt.subplots(figsize=(9, 7))
    for (g, c) in zip(groups, C.PALETTE):
        pts = [(p, w) for p, (w, gg) in zip(P, words) if gg == g]
        ax.scatter([p[0] for p, _ in pts], [p[1] for p, _ in pts], color=c, s=40, label=g)
        for p, w in pts:
            ax.annotate(w, p, xytext=(4, 3), textcoords="offset points", fontsize=9)
    ax.set_title("word2vec на російській прозі: PCA векторів слів")
    ax.legend()
    T.save(fig, "pca")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(np.convolve(losses, np.ones(200) / 200, "valid"), color=C.BLUE)
    ax.set_xlabel("крок")
    ax.set_ylabel("втрата SGNS")
    ax.set_title("Навчання word2vec")
    T.save(fig, "loss")
    T.close()
