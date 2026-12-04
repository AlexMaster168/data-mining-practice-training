"""
Глава 7.4. GloVe — розкладаємо матрицю правильно; порівняння з класичним підходом (PPMI + SVD, як в LSA)
і з word2vec. Усі три методи навчаються на тому ж корпусі прози.
  * матриця спільних входжень X (вікно ±5, вага 1/відстань), словник 10 000 слів;
  * GloVe: Σ f(X_ij)·(w_i·w̃_j + b_i + b̃_j − log X_ij)², f(x) = min(1, (x/x_max)^0.75);
    два варіанти: x_max = 100, як у статті (розрахована на мільярди слів), і x_max = 1 — під малий корпус;
    оптимізатор Adam по великих батчах (Adagrad з такими батчами робить замало кроків і недонавчається);
  * PPMI + усічене SVD: PPMI_ij = max(0, log P(i,j) / (P(i)·P_α(j))), α = 0.75;
  * порівняння: кореляція Спірмена з оцінками людей на HJ (RUSSE 2015), найближчі сусіди,
    AUC «близькі vs далекі пари» (лише 25 пар — шумно), аналогії.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.sparse.linalg import svds  # noqa: E402
import common as C  # noqa: E402
import text_utils as TU  # noqa: E402

T = C.Task(__file__)
C.seed_all()
V, DIM, WINDOW = 10000, 100, 5


def cooccurrence(docs):
    rows, cols, vals = [], [], []
    for d in docs:
        d = d[d < V]  # id відсортовані за частотою: беремо 10 000 найчастіших
        for off in range(1, WINDOW + 1):
            a, b = d[:-off], d[off:]
            rows += [a, b]
            cols += [b, a]
            vals += [np.full(len(a), 1.0 / off)] * 2
    return sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(V, V)).tocsr()


def glove(X, x_max=100.0, epochs=60, bs=65536, lr=0.01):
    torch.manual_seed(0)
    X = X.tocoo()
    i, j, x = torch.from_numpy(X.row).long(), torch.from_numpy(X.col).long(), torch.from_numpy(X.data).float()
    fx = torch.clamp((x / x_max) ** 0.75, max=1.0)
    logx = torch.log(x)
    W = torch.nn.Parameter((torch.rand(V, DIM) - 0.5) / DIM)
    Wc = torch.nn.Parameter((torch.rand(V, DIM) - 0.5) / DIM)
    b = torch.nn.Parameter(torch.zeros(V))
    bc = torch.nn.Parameter(torch.zeros(V))
    opt = torch.optim.Adam([W, Wc, b, bc], lr=lr)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        tot = 0.0
        for k in range(0, len(x), bs):
            p = perm[k:k + bs]
            pred = (W[i[p]] * Wc[j[p]]).sum(1) + b[i[p]] + bc[j[p]]
            loss = (fx[p] * (pred - logx[p]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(p)
        hist.append(tot / len(x))
    return (W + Wc).detach().numpy(), hist  # як у статті: сума векторів слова і контексту


def ppmi_svd(X, alpha=0.75):
    X = X.tocsr().astype(np.float64)
    total = X.sum()
    pw = np.asarray(X.sum(1)).ravel() / total
    pc = np.asarray(X.sum(0)).ravel() ** alpha
    pc /= pc.sum()
    Xc = X.tocoo()
    pmi = np.log(Xc.data / total / (pw[Xc.row] * pc[Xc.col]))
    keep = pmi > 0
    M = sparse.coo_matrix((pmi[keep], (Xc.row[keep], Xc.col[keep])), shape=X.shape).tocsr()
    U, S, _ = svds(M, k=DIM)
    return U * np.sqrt(S)


def evaluate(name, E, w2i, vocab):
    auc, r, u = TU.similarity_auc(E, w2i)
    rho, n = TU.hj_spearman(E, w2i)
    hits = sum(d in TU.analogy(E, w2i, vocab, a, b, c, 5) for a, b, c, d in TU.ANALOGIES)
    return {"метод": name, f"ρ Спірмена на HJ ({n} пар)": rho, "AUC схожості": auc, "cos близьких": r,
            "cos далеких": u, "аналогій у топ-5 (з 10)": hits}


if __name__ == "__main__":
    docs, authors, w2i_full, vocab_full, freq = TU.corpus()
    vocab = vocab_full[:V]
    w2i = {w: k for k, w in enumerate(vocab)}
    t0 = time.time()
    X = cooccurrence(docs)
    T.log(f"Матриця спільних входжень {V}×{V}: ненульових {X.nnz:,} ({X.nnz / V / V:.2%}), {time.time() - t0:.0f} с")
    hists, E_glove = {}, {}
    for xm in (100, 1):
        t0 = time.time()
        E_glove[xm], hists[xm] = glove(X, x_max=xm)
        T.log(f"GloVe (x_max = {xm}): {time.time() - t0:.0f} с, втрата {hists[xm][0]:.4f} → {hists[xm][-1]:.4f}")
    t0 = time.time()
    E_svd = ppmi_svd(X)
    T.log(f"PPMI + SVD: {time.time() - t0:.0f} с")
    w2v = np.load(C.DATA / "w2v_classic.npz")
    E_w2v = w2v["E"][:V]

    methods = {"word2vec (SGNS)": E_w2v, "GloVe, x_max = 100": E_glove[100], "GloVe, x_max = 1": E_glove[1],
               "PPMI + SVD": E_svd}
    df = pd.DataFrame([evaluate(n, E, w2i, vocab) for n, E in methods.items()])
    T.table(df, "comparison", ".3f")
    T.log(df.to_string(index=False))
    rows = []
    for w in TU.PROBES:
        nb = {n: ", ".join(x for x, _ in TU.neighbors(E, w2i, vocab, w, 5)) for n, E in methods.items()}
        rows.append({"слово": w, **nb})
    T.table(pd.DataFrame(rows), "neighbors")
    T.log(pd.DataFrame(rows).to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.3))
    for (xm, h), c in zip(hists.items(), (C.ORANGE, C.BLUE)):
        a1.semilogy(range(1, len(h) + 1), np.array(h) / h[0], color=c, label=f"x_max = {xm}")
    a1.set_xlabel("епоха")
    a1.set_ylabel("зважена втрата / втрата 1-ї епохи")
    a1.set_title("Навчання GloVe")
    a1.legend()
    hj_col = [c for c in df.columns if c.startswith("ρ Спірмена")][0]
    a2.bar(df["метод"], df[hj_col], color=[C.AQUA, C.ORANGE, C.BLUE, C.VIOLET])
    a2.set_ylabel("ρ Спірмена з оцінками людей")
    a2.set_title(hj_col.replace("ρ Спірмена на HJ", "Схожість слів: датасет HJ"))
    a2.tick_params(axis="x", labelsize=8.5)
    a2.grid(axis="x", visible=False)
    T.save(fig, "comparison")
    T.close()
