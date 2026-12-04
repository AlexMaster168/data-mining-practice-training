"""
Глава 6.2. Поширення помилки в RNN: затухаючі та вибухаючі градієнти.
Вимірюємо ||∂h_T / ∂x_t|| — наскільки останній стан мережі «чутливий» до входу t кроків тому.
  * проста RNN з матрицею W_hh, масштабованою до спектрального радіуса ρ = 0.5, 0.9, 1.0, 1.5;
  * проста RNN, LSTM, GRU зі стандартною ініціалізацією.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
C.seed_all()
SEQ, HID, IN = 120, 64, 8


def input_grad_norms(rnn, x):
    x = x.clone().requires_grad_(True)
    out, _ = rnn(x)
    out[:, -1].sum().backward()
    return x.grad.norm(dim=2).mean(0).numpy()[::-1]  # індекс 0 = останній крок


if __name__ == "__main__":
    x = torch.randn(32, SEQ, IN)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))
    rows = []
    for rho, c in zip((0.5, 0.9, 1.0, 1.5), C.PALETTE):
        torch.manual_seed(0)
        rnn = nn.RNN(IN, HID, batch_first=True, nonlinearity="tanh")
        with torch.no_grad():
            W = rnn.weight_hh_l0
            W.copy_(W / torch.linalg.eigvals(W).abs().max() * rho)
        g = input_grad_norms(rnn, x)
        a1.semilogy(g + 1e-30, color=c, label=f"ρ(W_hh) = {rho}")
        rows.append({"модель": f"RNN, ρ = {rho}", "‖∂h_T/∂x_T‖": g[0], "через 20 кроків": g[20], "через 100 кроків": g[100]})
    a1.set_xlabel("відстань у часі T − t")
    a1.set_ylabel("‖∂h_T / ∂x_t‖")
    a1.set_title("Проста RNN: спектральний радіус і затухання")
    a1.legend(fontsize=8)
    for cls, c in ((nn.RNN, C.ORANGE), (nn.GRU, C.AQUA), (nn.LSTM, C.BLUE)):
        torch.manual_seed(0)
        g = input_grad_norms(cls(IN, HID, batch_first=True), x)
        a2.semilogy(g + 1e-30, color=c, label=cls.__name__)
        rows.append({"модель": cls.__name__ + " (станд. ініц.)", "‖∂h_T/∂x_T‖": g[0], "через 20 кроків": g[20],
                     "через 100 кроків": g[100]})
    # Порада книги (розд. 6.3) і Йозефовича та ін. (2015): b_f ≈ 1…2, щоб на старті f ≈ σ(b_f) ≈ 0.73…0.88, а не 0.5
    for bf, ls in ((1.0, "--"), (2.0, ":")):
        torch.manual_seed(0)
        lstm = nn.LSTM(IN, HID, batch_first=True)
        with torch.no_grad():
            for b in (lstm.bias_ih_l0, lstm.bias_hh_l0):
                b[HID:2 * HID] = bf / 2  # у PyTorch порядок вентилів: i, f, g, o; два зсуви додаються
        g = input_grad_norms(lstm, x)
        a2.semilogy(g + 1e-30, color=C.BLUE, ls=ls, label=f"LSTM, зсув вентиля забування {bf:g}")
        rows.append({"модель": f"LSTM, b_f = {bf:g}", "‖∂h_T/∂x_T‖": g[0], "через 20 кроків": g[20],
                     "через 100 кроків": g[100]})
    a2.set_xlabel("відстань у часі T − t")
    a2.set_title("Стандартна ініціалізація: RNN vs GRU vs LSTM")
    a2.legend()
    T.save(fig, "gradient_norms")
    df = pd.DataFrame(rows)
    T.table(df, "gradient_norms", ".3g")
    T.log(df.to_string(index=False))
    T.close()
