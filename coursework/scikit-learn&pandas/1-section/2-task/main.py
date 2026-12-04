"""
Курсовий проект, частина 1. Завдання 2 — заповнення відсутніх значень у числових рядах.
Парний варіант (мій, 16): пропуски заповнюються СЕРЕДНІМ значенням ряду; непарний — МЕДІАНОЮ.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from kp_common import VARIANTS, COLORS, Log, dirs  # noqa: E402


def solve(EVEN, tag, name):
    HERE, RES, IMG = dirs(__file__, tag)
    log = Log()
    df = pd.read_csv(HERE / "2.csv")
    num = df.select_dtypes(include=np.number).columns          # лише числові ряди
    log(f"Варіант: {name}: заповнення {'середнім' if EVEN else 'медіаною'}; {df.shape[0]} рядків")
    log("Пропусків по стовпцях:\n" + df[num].isna().sum().to_string())
    log(f"Усього пропусків: {int(df[num].isna().sum().sum())} із {df[num].size} значень")

    # Значення для заповнення рахуються ДО заповнення, лише по наявних даних
    fill = df[num].mean() if EVEN else df[num].median()
    log("\nЗначення для заповнення:\n" + fill.round(6).to_string())
    filled = df.copy()
    filled[num] = df[num].fillna(fill)
    log(f"Пропусків після заповнення: {int(filled[num].isna().sum().sum())}")

    # Заповнення центральним значенням зміщує розподіл до центру і зменшує розкид — показуємо це
    stats = pd.DataFrame({"середнє до": df[num].mean(), "середнє після": filled[num].mean(),
                          "медіана до": df[num].median(), "медіана після": filled[num].median(),
                          "СКВ до": df[num].std(), "СКВ після": filled[num].std()})
    log("\n" + stats.round(4).to_string())
    filled.to_csv(RES / "2_filled.csv", index=False)

    fig, axes = plt.subplots(1, len(num), figsize=(12, 3.6), sharey=True)
    for ax, col, c in zip(axes, num, COLORS):
        known = df[col].notna()
        ax.scatter(np.flatnonzero(known), df.loc[known, col], s=16, color=c, label="наявні")
        ax.scatter(np.flatnonzero(~known), filled.loc[~known, col], s=40, marker="x", color="#191919",
                   label="заповнені")
        ax.axhline(fill[col], color="#666666", ls=":", lw=1)
        ax.set_title(col)
        ax.set_xlabel("номер рядка")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Заповнення пропусків {'середнім значенням' if EVEN else 'медіаною'} ряду", fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMG / "filled.png", bbox_inches="tight")
    log.save(RES / "protocol.txt")


if __name__ == "__main__":
    for even, tag, name in VARIANTS:
        print(f"\n######## {name} варіант ########")
        solve(even, tag, name)
