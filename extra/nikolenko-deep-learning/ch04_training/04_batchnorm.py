"""
Глава 4.3. Нормалізація за міні-батчами (Batch Normalization, Іоффе і Сегеді, 2015).
MLP 784–(256×5)–10 з сигмоїдами: з BN і без, при різних швидкостях навчання.
BN дозволяє брати набагато більшу швидкість навчання і сходиться швидше; без BN глибока сигмоїдна мережа
навчається повільно або взагалі стоїть на місці.
Додатково: розподіл пре-активацій останнього прихованого шару по ходу навчання (внутрішній коваріаційний зсув).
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
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
SIZES = [784] + [256] * 5 + [10]

if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    rows, curves = [], {}
    for lr in (0.01, 0.1, 1.0):
        for bn in (False, True):
            torch.manual_seed(0)
            net = U.MLP(SIZES, act=nn.Sigmoid, batchnorm=bn)
            opt = torch.optim.SGD(net.parameters(), lr=lr)
            h = U.fit(net, opt, Xtr, ytr, Xte, yte, epochs=2, bs=64, eval_every=100, log=lambda *_: None)
            curves[(lr, bn)] = h
            rows.append({"η": lr, "BatchNorm": "так" if bn else "ні", "test acc після 2 епох": h[-1]["test_acc"]})
            T.log(f"η = {lr:<5} BN = {bn!s:5}: test acc {h[-1]['test_acc']:.4f}")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, lr in zip(axes, (0.01, 0.1, 1.0)):
        for bn, c in ((False, C.ORANGE), (True, C.BLUE)):
            h = curves[(lr, bn)]
            ax.plot([r["step"] for r in h], [r["test_acc"] for r in h], color=c, label="з BN" if bn else "без BN")
        ax.set_title(f"5 сигмоїдних шарів, SGD η = {lr}")
        ax.set_xlabel("крок")
        ax.legend()
    axes[0].set_ylabel("точність на тесті")
    T.save(fig, "curves")

    # Розподіл пре-активацій 5-го шару під час навчання без BN і з BN
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, bn in zip(axes, (False, True)):
        torch.manual_seed(0)
        net = U.MLP(SIZES, act=nn.Sigmoid, batchnorm=bn)
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        x = Xte[:1000]
        lin = [m for m in net.net if isinstance(m, nn.Linear)][4]
        qs = []
        perm = torch.randperm(len(Xtr))
        for step in range(301):
            if step % 30 == 0:
                acts = {}
                hk = lin.register_forward_hook(lambda m, i, o: acts.setdefault("z", o.detach()))
                net.eval()
                with torch.no_grad():
                    net(x)
                hk.remove()
                net.train()
                qs.append(np.percentile(acts["z"].numpy(), [15, 50, 85], axis=0).mean(1))
            idx = perm[step * 64:(step + 1) * 64]
            loss = nn.functional.cross_entropy(net(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        qs = np.array(qs)
        st = np.arange(len(qs)) * 30
        ax.fill_between(st, qs[:, 0], qs[:, 2], color=C.BLUE, alpha=0.2, label="15–85 перцентилі")
        ax.plot(st, qs[:, 1], color=C.BLUE, label="медіана")
        ax.set_title(("з BN" if bn else "без BN") + ": пре-активації 5-го шару (до BN)")
        ax.set_xlabel("крок")
        ax.legend(fontsize=8)
    T.save(fig, "covariate_shift")
    T.close()
