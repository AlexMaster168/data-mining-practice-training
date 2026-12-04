"""
Глава 5.2. Згортки і згорткові мережі — операція згортки з нуля на NumPy.
  * класичні фільтри (Собель, Лаплас, розмиття, різкість) на цифрі MNIST;
  * максимум-пулінг 2×2;
  * перевірка власної реалізації проти scipy.signal.correlate2d;
  * рецептивне поле: як воно росте з кількістю шарів 3×3 (і з пулінгом).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import correlate2d  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)


def conv2d(img, k, stride=1, pad=0):
    """«Згортка» в сенсі нейромереж (крос-кореляція): out[i,j] = Σ img[i+u, j+v]·k[u,v]."""
    if pad:
        img = np.pad(img, pad)
    kh, kw = k.shape
    H = (img.shape[0] - kh) // stride + 1
    W = (img.shape[1] - kw) // stride + 1
    out = np.empty((H, W))
    for i in range(H):
        for j in range(W):
            out[i, j] = np.sum(img[i * stride:i * stride + kh, j * stride:j * stride + kw] * k)
    return out


def maxpool(img, s=2):
    H, W = img.shape[0] // s, img.shape[1] // s
    return img[:H * s, :W * s].reshape(H, s, W, s).max(axis=(1, 3))


FILTERS = {
    "Собель X (верт. краї)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "Собель Y (гориз. краї)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),
    "Лаплас": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
    "розмиття 5×5": np.ones((5, 5)) / 25,
    "різкість": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
}

if __name__ == "__main__":
    Xtr, ytr, _, _ = C.mnist_numpy()
    img = Xtr[np.flatnonzero(ytr == 7)[0]].reshape(28, 28)
    k = FILTERS["Собель X (верт. краї)"]
    err = np.abs(conv2d(img, k) - correlate2d(img, k, mode="valid")).max()
    T.log(f"Власна згортка vs scipy.signal.correlate2d: max |різниця| = {err:.2e}")

    fig, axes = plt.subplots(1, len(FILTERS) + 2, figsize=(17, 3))
    axes[0].imshow(img, cmap="gray_r")
    axes[0].set_title("вхід 28×28")
    for ax, (name, f) in zip(axes[1:], FILTERS.items()):
        out = conv2d(img, f, pad=f.shape[0] // 2)
        m = np.abs(out).max()
        ax.imshow(out, cmap="RdBu_r" if out.min() < 0 else "gray_r", vmin=-m if out.min() < 0 else None, vmax=m)
        ax.set_title(name, fontsize=9)
    mp = maxpool(np.maximum(conv2d(img, k, pad=1), 0))
    axes[-1].imshow(mp, cmap="gray_r")
    axes[-1].set_title("ReLU(Собель X) → maxpool 2×2\n14×14", fontsize=9)
    for ax in axes:
        ax.axis("off")
    T.save(fig, "filters")

    rows = []
    rf, jump = 1, 1
    for layer in range(1, 9):
        rf += 2 * jump  # згортка 3×3, крок 1
        r = {"шар": layer, "RF без пулінгу": 1 + 2 * layer}
        if layer % 2 == 0:
            jump *= 2   # пулінг 2×2 після кожних двох згорток подвоює «крок» між нейронами
        r["RF з пулінгом після кожних 2 шарів"] = rf
        rows.append(r)
    df = pd.DataFrame(rows)
    T.table(df, "receptive_field")
    T.log(df.to_string(index=False))
    T.close()
