"""
Глава 5.4. Сучасні згорткові архітектури: залишкові зв'язки (ResNet, He et al., 2015).
Проблема деградації: «звичайна» глибока CNN навчається гірше за неглибоку — не через оверфітинг,
а через складність оптимізації. Залишковий блок y = x + F(x) пропускає градієнт напряму.
Порівнюємо на Fashion-MNIST мережі з 8, 20 і 44 згорткових шарів: plain vs residual (однакова ширина, BN).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402
import torch_utils as U  # noqa: E402

T = C.Task(__file__)
C.seed_all()
WIDTH = 16


class Block(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        self.f = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False), nn.BatchNorm2d(WIDTH), nn.ReLU(),
                               nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False), nn.BatchNorm2d(WIDTH))

    def forward(self, x):
        return torch.relu(x + self.f(x) if self.residual else self.f(x))


def net(n_layers, residual):
    blocks = (n_layers - 2) // 2
    half = blocks // 2
    return nn.Sequential(
        nn.Conv2d(1, WIDTH, 3, padding=1), nn.BatchNorm2d(WIDTH), nn.ReLU(),
        *[Block(residual) for _ in range(half)], nn.MaxPool2d(2),
        *[Block(residual) for _ in range(blocks - half)], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(WIDTH, 10))


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors(fashion=True)
    Xtr, ytr = Xtr[:20000], ytr[:20000]
    Xte, yte = Xte[:3000], yte[:3000]
    rows, curves = [], {}
    for depth in (8, 20, 44):
        for res in (False, True):
            name = f"{depth} шарів, {'residual' if res else 'plain'}"
            torch.manual_seed(0)
            m = net(depth, res)
            h = U.fit(m, torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9), Xtr, ytr, Xte, yte,
                      epochs=2, bs=128, eval_every=20, log=T.log)
            curves[name] = h
            tail = [r["train_loss_batch"] for r in h[-5:]]
            rows.append({"мережа": name, "параметрів": U.count_params(m),
                         "train loss (останні батчі)": sum(tail) / len(tail), "test acc": h[-1]["test_acc"]})
            T.log(f"{name}: параметрів {U.count_params(m):,}, test acc {h[-1]['test_acc']:.4f}")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")
    T.log("\n" + df.to_string(index=False))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))
    colors = {8: C.AQUA, 20: C.ORANGE, 44: C.RED}
    for name, h in curves.items():
        depth = int(name.split()[0])
        ls = "-" if "residual" in name else "--"
        st = [r["step"] for r in h]
        a1.plot(st, U.smooth([r["train_loss_batch"] for r in h], 3).tolist() + [None] * 2, ls, color=colors[depth],
                label=name)
        a2.plot(st, [r["test_acc"] for r in h], ls, color=colors[depth], label=name)
    a1.set_yscale("log")
    a1.set_title("Втрата на батчах (пунктир — plain, суцільна — residual)")
    a2.set_title("Точність на тесті")
    for a in (a1, a2):
        a.set_xlabel("крок")
        a.legend(fontsize=8)
    T.save(fig, "degradation")
    T.close()
