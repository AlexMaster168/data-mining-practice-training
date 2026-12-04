"""
Глава 4.1. Регуляризація в нейронних мережах.
Щоб побачити оверфітинг, навчаємо великий MLP (784–800–800–10) лише на 2000 прикладах MNIST і порівнюємо:
  без регуляризації · L2 (weight decay) · дропаут 0.5 · раннє зупинення · дропаут + L2.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
N_TRAIN, EPOCHS = 2000, 60

if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(Xtr), generator=g)[:N_TRAIN]
    Xs, ys = Xtr[idx], ytr[idx]
    configs = {"без регуляризації": dict(dropout=0.0, l2=0.0), "L2 (λ = 5e-4)": dict(dropout=0.0, l2=5e-4),
               "дропаут 0.5": dict(dropout=0.5, l2=0.0), "дропаут 0.5 + L2": dict(dropout=0.5, l2=5e-4)}
    hists = {}
    for name, cfg in configs.items():
        torch.manual_seed(0)
        net = U.MLP([784, 800, 800, 10], dropout=cfg["dropout"])
        opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
        T.log(f"\n{name}:")
        hists[name] = pd.DataFrame(U.fit(net, opt, Xs, ys, Xte, yte, epochs=EPOCHS, bs=64, l2=cfg["l2"],
                                         log=lambda s: None))
        h = hists[name]
        T.log(f"  фінал: train acc {h.train_acc.iloc[-1]:.4f}, test acc {h.test_acc.iloc[-1]:.4f}, "
              f"test loss {h.test_loss.iloc[-1]:.3f}; найкраща test loss {h.test_loss.min():.3f} на епосі "
              f"{int(h.epoch[h.test_loss.idxmin()])}")
    rows = []
    for name, h in hists.items():
        best = h.test_loss.idxmin()
        rows.append({"метод": name, "train acc": h.train_acc.iloc[-1], "test acc (фінал)": h.test_acc.iloc[-1],
                     "test loss (фінал)": h.test_loss.iloc[-1],
                     "раннє зупинення: епоха": int(h.epoch[best]), "раннє зупинення: test acc": h.test_acc[best]})
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")
    T.log("\n" + df.to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    for (name, h), c in zip(hists.items(), C.PALETTE):
        a1.plot(h.epoch, h.test_loss, color=c, label=name)
        a1.plot(h.epoch, h.train_loss, color=c, ls=":", lw=1)
        a2.plot(h.epoch, h.test_acc, color=c, label=name)
    a1.set_yscale("log")
    a1.set_title("Втрата: суцільна — тест, пунктир — train")
    a1.set_xlabel("епоха")
    a2.set_title(f"Точність на тесті (навчання на {N_TRAIN} прикладах)")
    a2.set_xlabel("епоха")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    T.save(fig, "curves")
    T.close()
