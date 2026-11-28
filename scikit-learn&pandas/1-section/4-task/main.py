"""
Курсовий проект, частина 1. Завдання 4 — кореляція та екстремум.
Парний варіант (мій, 16): кореляція між ПЕРШИМ і ТРЕТІМ рядами; максимальний елемент ДРУГОГО стовпця.
Непарний варіант: кореляція між ПЕРШИМ і ДРУГИМ рядами; мінімальний елемент ПЕРШОГО стовпця.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from kp_common import VARIANTS, COLORS, Log, dirs  # noqa: E402


def solve(EVEN, tag, name):
    HERE, RES, IMG = dirs(__file__, tag)
    log = Log()
    df = pd.read_csv(HERE / "4.csv")
    log(f"Варіант: {name}; {df.shape[0]} рядків, ряди {list(df.columns)}")
    a, b = (df.columns[0], df.columns[2]) if EVEN else (df.columns[0], df.columns[1])

    r = df[a].corr(df[b])                       # коефіцієнт кореляції Пірсона
    r_s = df[a].corr(df[b], method="spearman")  # рангова кореляція — для перевірки
    log(f"Кореляція Пірсона {a}–{b}: {r:.4f}; Спірмена: {r_s:.4f}")
    strength = "дуже сильна" if abs(r) > 0.9 else "сильна" if abs(r) > 0.7 else "помірна" if abs(r) > 0.3 else "слабка"
    log(f"Висновок: {strength} {'від’ємна' if r < 0 else 'додатна'} кореляція")
    log("\nПовна кореляційна матриця:\n" + df.corr().round(4).to_string())

    if EVEN:
        col = df.columns[1]
        log(f"\nМаксимальний елемент у стовпці {col}: {df[col].max()} (рядок {df[col].idxmax() + 2} у файлі)")
    else:
        col = df.columns[0]
        log(f"\nМінімальний елемент у стовпці {col}: {df[col].min()} (рядок {df[col].idxmin() + 2} у файлі)")

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.scatter(df[a], df[b], s=36, color=COLORS[0], edgecolor="white", lw=1)
    ax.set_xlabel(a)
    ax.set_ylabel(b)
    ax.set_title(f"{a} vs {b}: R = {r:.3f}")
    fig.tight_layout()
    fig.savefig(IMG / "scatter.png", bbox_inches="tight")
    log.save(RES / "protocol.txt")


if __name__ == "__main__":
    for even, tag, name in VARIANTS:
        print(f"\n######## {name} варіант ########")
        solve(even, tag, name)
