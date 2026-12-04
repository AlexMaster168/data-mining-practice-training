"""
Глава 3.6. Приклад: розпізнавання рукописних цифр (у книзі — TensorFlow, тут — чистий NumPy).
  1) softmax-регресія (один шар) — як у книзі; ваги кожного класу як зображення 28×28;
  2) двошаровий перцептрон 784–256–10 з ReLU, міні-батчевий SGD з моментом;
  3) криві навчання, матриця помилок, приклади помилок.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def one_hot(y, k=10):
    return np.eye(k, dtype=np.float32)[y]


def train(model, Xtr, ytr, Xte, yte, epochs, lr, bs=128, mom=0.9):
    vel = [np.zeros_like(p) for p in model["params"]]
    hist = []
    n = len(Xtr)
    for ep in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            grads = model["grad"](Xtr[idx], one_hot(ytr[idx]))
            for p, g, v in zip(model["params"], grads, vel):
                v *= mom
                v -= lr * g
                p += v
        tr_acc = np.mean(model["predict"](Xtr[:10000]).argmax(1) == ytr[:10000])
        te_acc = np.mean(model["predict"](Xte).argmax(1) == yte)
        hist.append((ep + 1, tr_acc, te_acc))
        T.log(f"  епоха {ep + 1}: train {tr_acc:.4f}, test {te_acc:.4f}")
    return hist


def softmax_regression():
    W = np.zeros((784, 10), np.float32)
    b = np.zeros(10, np.float32)

    def predict(X):
        return softmax(X @ W + b)

    def grad(X, Y):
        d = (predict(X) - Y) / len(X)  # ∂L/∂z для softmax + перехресної ентропії
        return [X.T @ d, d.sum(0)]
    return {"params": [W, b], "predict": predict, "grad": grad}


def mlp(h=256):
    rng = np.random.default_rng(0)
    W1 = (rng.normal(0, np.sqrt(2 / 784), (784, h))).astype(np.float32)  # ініціалізація He
    b1 = np.zeros(h, np.float32)
    W2 = (rng.normal(0, np.sqrt(2 / h), (h, 10))).astype(np.float32)
    b2 = np.zeros(10, np.float32)
    cache = {}

    def predict(X):
        cache["z1"] = X @ W1 + b1
        cache["h"] = np.maximum(cache["z1"], 0)
        return softmax(cache["h"] @ W2 + b2)

    def grad(X, Y):
        d2 = (predict(X) - Y) / len(X)
        d1 = (d2 @ W2.T) * (cache["z1"] > 0)
        return [X.T @ d1, d1.sum(0), cache["h"].T @ d2, d2.sum(0)]
    return {"params": [W1, b1, W2, b2], "predict": predict, "grad": grad}


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_numpy()
    T.log(f"MNIST: train {Xtr.shape}, test {Xte.shape}")
    results, hists = {}, {}
    for name, model, ep, lr in (("softmax-регресія", softmax_regression(), 10, 0.1), ("MLP 784-256-10", mlp(), 12, 0.05)):
        T.log(f"\n{name}:")
        t0 = time.time()
        hists[name] = train(model, Xtr, ytr, Xte, yte, ep, lr)
        results[name] = model
        T.log(f"  час {time.time() - t0:.1f} с")
    df = pd.DataFrame([{"модель": k, "test accuracy": v[-1][2], "train accuracy (10k)": v[-1][1],
                        "параметрів": sum(p.size for p in results[k]["params"])} for k, v in hists.items()])
    T.table(df, "summary", ".4f")
    T.log("\n" + df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, h), c in zip(hists.items(), (C.ORANGE, C.BLUE)):
        h = np.array(h)
        ax.plot(h[:, 0], 1 - h[:, 2], "o-", color=c, label=f"{name}: test")
        ax.plot(h[:, 0], 1 - h[:, 1], "--", color=c, alpha=0.7, label=f"{name}: train")
    ax.set_yscale("log")
    ax.set_xlabel("епоха")
    ax.set_ylabel("частка помилок")
    ax.set_title("MNIST на NumPy: помилка класифікації")
    ax.legend(fontsize=8)
    T.save(fig, "curves")

    W = results["softmax-регресія"]["params"][0]
    fig, axes = plt.subplots(1, 10, figsize=(15, 1.9))
    for k, ax in enumerate(axes):
        v = W[:, k].reshape(28, 28)
        m = np.abs(v).max()
        ax.imshow(v, cmap="RdBu_r", vmin=-m, vmax=m)
        ax.set_title(str(k))
        ax.axis("off")
    fig.suptitle("Ваги softmax-регресії: «шаблон» кожної цифри (червоне +, синє −)", fontweight="bold")
    T.save(fig, "softmax_weights")

    pred = results["MLP 784-256-10"]["predict"](Xte).argmax(1)
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (yte, pred), 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    a1.imshow(np.log1p(cm), cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                a1.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if i == j else C.INK)
    a1.set_xticks(range(10))
    a1.set_yticks(range(10))
    a1.set_xlabel("передбачено")
    a1.set_ylabel("справжня цифра")
    a1.set_title("MLP: матриця помилок")
    a1.grid(False)
    wrong = np.flatnonzero(pred != yte)[:24]
    a2.axis("off")
    a2.set_title("Приклади помилок (справжня → передбачена)")
    for i, idx in enumerate(wrong):
        sub = fig.add_axes([0.53 + (i % 8) * 0.057, 0.62 - (i // 8) * 0.25, 0.05, 0.2])
        sub.imshow(Xte[idx].reshape(28, 28), cmap="gray_r")
        sub.set_title(f"{yte[idx]}→{pred[idx]}", fontsize=8)
        sub.axis("off")
    fig.savefig(T.img / f"{T.name}_errors.png", bbox_inches="tight")
    plt.close(fig)
    T.close()
