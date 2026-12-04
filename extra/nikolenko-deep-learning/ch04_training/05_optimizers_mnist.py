"""
Глава 4.4–4.5 на реальній задачі: ті самі оптимізатори з PyTorch на MNIST (MLP 784–256–256–10).
Кожен — зі своєю «типовою» швидкістю навчання; дивимось на швидкість спадання втрати і фінальну точність.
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
OPTS = {
    "SGD (η=0.05)": lambda p: torch.optim.SGD(p, lr=0.05),
    "Momentum (η=0.05)": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
    "Nesterov (η=0.05)": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True),
    "Adagrad (η=0.01)": lambda p: torch.optim.Adagrad(p, lr=0.01),
    "RMSprop (η=1e-3)": lambda p: torch.optim.RMSprop(p, lr=1e-3),
    "Adadelta (η=1)": lambda p: torch.optim.Adadelta(p, lr=1.0),
    "Adam (η=1e-3)": lambda p: torch.optim.Adam(p, lr=1e-3),
}

if __name__ == "__main__":
    Xtr, ytr, Xte, yte = C.mnist_tensors()
    rows, curves = [], {}
    for name, make in OPTS.items():
        torch.manual_seed(0)
        net = U.MLP([784, 256, 256, 10])
        h = U.fit(net, make(net.parameters()), Xtr, ytr, Xte, yte, epochs=3, bs=128, eval_every=50, log=lambda *_: None)
        curves[name] = h
        rows.append({"оптимізатор": name, "test loss": h[-1]["test_loss"], "test acc (3 епохи)": h[-1]["test_acc"],
                     "test acc після 200 кроків": next(r["test_acc"] for r in h if r["step"] >= 200)})
        T.log(f"{name:20s}: test acc {h[-1]['test_acc']:.4f}")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".4f")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))
    for (name, h), c in zip(curves.items(), C.PALETTE):
        a1.plot([r["step"] for r in h], [r["test_loss"] for r in h], color=c, label=name)
        a2.plot([r["step"] for r in h], [r["test_acc"] for r in h], color=c, label=name)
    a1.set_yscale("log")
    a1.set_title("Втрата на тесті")
    a2.set_title("Точність на тесті")
    a2.set_ylim(0.85, 0.99)
    for a in (a1, a2):
        a.set_xlabel("крок (батч 128)")
        a.legend(fontsize=8)
    T.save(fig, "curves")
    T.close()
