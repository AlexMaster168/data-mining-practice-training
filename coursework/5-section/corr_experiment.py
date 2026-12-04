"""Спільний експеримент для завдань 5.1 та 5.2: Алгоритм 5.4 генерування послідовностей
ПВЧ із заданим коефіцієнтом кореляції R* = 1 − α."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm

ALPHA = np.round(np.arange(0, 1.0001, 0.01), 2)


def algorithm_5_4(x, alpha, gen, negative=False):
    """Крок 1: Y = копія X (або −X для від'ємної кореляції);
    Кроки 2–4: перші K = int(α·N) елементів замінюються незалежною послідовністю Z
    з тим самим законом розподілу, що й у Y.
    Для від'ємної кореляції Y = −X має розподіл −X, тому і заміна береться як −Z: якщо
    вставляти Z з розподілу X, то при ненульовому середньому (у 5.2 M = SN = 16) отримаємо
    зсув середнього, і залежність R = −(1 − α) зламається."""
    y = -x.copy() if negative else x.copy()
    K = int(alpha * len(x))
    if K:
        z = gen(K)
        y[:K] = -z if negative else z
    return y


def run(gen, title, img_dir, res_dir, prefix, sizes=(100, 100000)):
    np.random.seed(78363 + dm.GN + dm.SN)
    curves, rows = {}, []
    for N in sizes:
        x = gen(N)
        for sign in (False, True):
            R = np.array([dm.corr_coeff(x, algorithm_5_4(x, a, gen, sign)) for a in ALPHA])
            curves[(N, sign)] = R
        theory = 1 - ALPHA
        rows.append({"N": N,
                     "max|R − (1−α)|": np.max(np.abs(curves[(N, False)] - theory)),
                     "СКВ відхилення від теорії": np.std(curves[(N, False)] - theory),
                     "max|R + (1−α)| (від'ємна)": np.max(np.abs(curves[(N, True)] + theory))})
        print(f"N = {N:>6}: max відхилення R від 1−α = {rows[-1]['max|R − (1−α)|']:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, sign, sgn_txt in ((ax1, False, "додатна"), (ax2, True, "від'ємна")):
        ax.plot(ALPHA, (-1 if sign else 1) * (1 - ALPHA), color=dm.INK_2, lw=1.2, ls="--",
                label="Теорія R = ±(1 − α)")
        for N, c in zip(sizes, (dm.C_ORANGE, dm.C_BLUE)):
            ax.plot(ALPHA, curves[(N, sign)], color=c, lw=1.6 if N > 1000 else 1.2,
                    marker=None if N > 1000 else "o", ms=3, label=f"N = {N}")
        ax.set_xlabel("Доля замінених елементів α")
        ax.set_title(f"{sgn_txt} кореляція")
        ax.legend()
    ax1.set_ylabel("R(X, Y)")
    fig.suptitle(title, fontweight="bold")
    dm.save_fig(fig, img_dir / f"{prefix}_corr_vs_alpha.png")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for N, c in zip(sizes, (dm.C_ORANGE, dm.C_BLUE)):
        ax.plot(ALPHA, curves[(N, False)] - (1 - ALPHA), color=c, label=f"N = {N}")
    ax.axhline(0, color=dm.AXIS, lw=1)
    ax.set_xlabel("α")
    ax.set_ylabel("R − (1 − α)")
    ax.set_title("Відхилення від теоретичної залежності (5.33)")
    ax.legend()
    dm.save_fig(fig, img_dir / f"{prefix}_deviation.png")

    df = pd.DataFrame(rows)
    dm.save_table(df, res_dir / f"table_{prefix}")
    sample = pd.DataFrame({"α": ALPHA[::10], **{f"R, N={N}": curves[(N, False)][::10] for N in sizes}})
    dm.save_table(sample, res_dir / f"table_{prefix}_R_samples", floatfmt=".4f")
    return df
