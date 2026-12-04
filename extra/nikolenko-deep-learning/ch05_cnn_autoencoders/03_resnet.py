"""
Глава 5.4. Сучасні згорткові архітектури: залишкові зв'язки (ResNet, He et al., 2015).
Проблема деградації: «звичайна» глибока CNN навчається гірше за неглибоку — не через оверфітинг,
а через складність оптимізації. Залишковий блок y = x + F(x) пропускає градієнт напряму.
Порівнюємо на Fashion-MNIST мережі з 8, 20 і 44 згорткових шарів: plain vs residual (однакова ширина, BN).
Як у He et al.: головна метрика — втрата на НАВЧАЛЬНІЙ вибірці (деградація — це проблема оптимізації, а не
перенавчання); 5 епох, SGD з моментом і косинусним розкладом кроку; 6 мереж навчаються паралельно.
"""
import sys
import time
from multiprocessing import Pool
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


EPOCHS, BS = 5, 128


def run(args):
    depth, res = args
    torch.set_num_threads(1)
    Xtr, ytr, Xte, yte = C.mnist_tensors(fashion=True)
    Xtr, ytr = Xtr[:20000], ytr[:20000]
    torch.manual_seed(0)
    m = net(depth, res)
    steps = EPOCHS * ((len(Xtr) + BS - 1) // BS)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist, step, t0 = [], 0, time.time()
    for _ in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), BS):
            idx = perm[i:i + BS]
            loss = nn.functional.cross_entropy(m(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 52 == 0 or step == steps:
                trl, tra = U.evaluate(m, Xtr[:5000], ytr[:5000])
                hist.append({"step": step, "train_loss": trl, "train_acc": tra})
                m.train()
    trl, tra = U.evaluate(m, Xtr[:10000], ytr[:10000])
    tel, tea = U.evaluate(m, Xte, yte)
    return {"мережа": f"{depth} шарів, {'residual' if res else 'plain'}", "параметрів": U.count_params(m),
            "train loss": trl, "train acc": tra, "test acc": tea, "час, с": time.time() - t0}, hist


if __name__ == "__main__":
    jobs = [(d, r) for d in (8, 20, 44) for r in (False, True)]
    with Pool(len(jobs)) as pool:
        out = pool.map(run, jobs)
    rows = [o[0] for o in out]
    curves = {o[0]["мережа"]: o[1] for o in out}
    for r in rows:
        T.log(f"{r['мережа']}: train loss {r['train loss']:.4f}, train acc {r['train acc']:.4f}, "
              f"test acc {r['test acc']:.4f} ({r['час, с']:.0f} с)")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))
    colors = {8: C.AQUA, 20: C.ORANGE, 44: C.RED}
    for name, h in curves.items():
        depth = int(name.split()[0])
        ls = "-" if "residual" in name else "--"
        st = [r["step"] for r in h]
        a1.plot(st, [r["train_loss"] for r in h], ls, color=colors[depth], label=name)
        a2.plot(st, [1 - r["train_acc"] for r in h], ls, color=colors[depth], label=name)
    a1.set_yscale("log")
    a1.set_title("Втрата на навчальній вибірці (пунктир — plain, суцільна — residual)")
    a2.set_yscale("log")
    a2.set_title("Помилка на навчальній вибірці")
    for a in (a1, a2):
        a.set_xlabel("крок")
        a.legend(fontsize=8)
    T.save(fig, "degradation")
    T.close()
