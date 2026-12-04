"""Спільні функції розділу 6: зчитування dataset криптовалют (CoinGecko) та кореляційна матриця."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import dm_library as dm

DATA_DIR = Path(__file__).resolve().parent / "datasets" / "crypto_coins"          # свіжі дані (CoinGecko API)
DATA_DIR_2024 = Path(__file__).resolve().parent / "datasets" / "crypto_coins_2024"  # знімок посібника
COINS = [  # (файл, абревіатура за табл. 6.1, назва)
    ("0_bitcoin.csv", "BTC", "Bitcoin"),
    ("1_ethereum.csv", "ETH", "Ethereum"),
    ("2_tether.csv", "USDT", "Tether"),
    ("3_bnb_usd.csv", "BNB", "BNB"),
    ("4_solana.csv", "SOL", "Solana"),
    ("5_lido_staked.csv", "STETH", "Lido Staked Ether"),
    ("6_xrp.csv", "XRP", "XRP"),
    ("7_usdc.csv", "USDC", "USDC"),
    ("8_dodecoin.csv", "DOGE", "Dogecoin"),
    ("9_cardano.csv", "ADA", "Cardano"),
]
HIGH, LOW = 0.85, 0.10  # пороги високої/низької кореляції (коментар до табл. 6.4)

# Дивергентна шкала: два полюси + нейтральний сірий центр
CMAP = LinearSegmentedColormap.from_list("div", [dm.C_ORANGE, "#efefef", dm.C_BLUE])


def load_coin(file, data_dir=DATA_DIR):
    df = pd.read_csv(data_dir / file)
    df["date"] = pd.to_datetime(df["snapped_at"].str[:10])
    for c in ("price", "market_cap", "total_volume"):
        df[c] = dm.changing_types(c, df, False)
    return df.drop_duplicates("date").set_index("date").sort_index()


def load_panel(column, data_dir=DATA_DIR):
    """Таблиця дата × криптовалюта для заданої характеристики."""
    return pd.DataFrame({abbr: load_coin(f, data_dir)[column] for f, abbr, _ in COINS})


def last_year(panel, days=365):
    end = panel.dropna().index.max()
    p = panel.loc[end - pd.Timedelta(days=days - 1):end]
    return p.interpolate(limit_direction="both")  # поодинокі пропуски — лінійна інтерполяція


def corr_matrix(panel):
    cols = panel.columns
    M = np.array([[dm.corr_coeff(panel[a].values, panel[b].values) for b in cols] for a in cols])
    return pd.DataFrame(M, index=cols, columns=cols)


def corr_table_markdown(M):
    """Нижньотрикутна таблиця за формою табл. 6.4 з позначками високої/низької кореляції."""
    cols = list(M.columns)
    lines = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for i, a in enumerate(cols):
        cells = []
        for j in range(len(cols)):
            if j > i:
                cells.append("")
                continue
            v = M.iloc[i, j]
            s = f"{v:.3f}"
            if i != j and v > HIGH:
                s = f"**{s}**"
            elif abs(v) < LOW:
                s = f"_{s}_"
            cells.append(s)
        lines.append(f"| **{a}** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_heatmap(M, title, path):
    n = len(M)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    data = np.ma.array(M.values, mask=mask)
    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(data, cmap=CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(n), M.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), M.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(n):
        for j in range(i + 1):
            v = M.values[i, j]
            weight = "bold" if (i != j and v > HIGH) or abs(v) < LOW else "normal"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.75 else dm.INK, fontweight=weight)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("R")
    ax.set_title(title)
    dm.save_fig(fig, path)


def plot_small_multiples(panel, ylabel, title, path, log=True):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.5), sharex=True)
    for ax, col in zip(axes.ravel(), panel.columns):
        ax.plot(panel.index, panel[col], color=dm.C_BLUE, lw=1.2)
        ax.set_title(col, fontsize=10)
        if log:
            ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(title, fontweight="bold")
    dm.save_fig(fig, path)
