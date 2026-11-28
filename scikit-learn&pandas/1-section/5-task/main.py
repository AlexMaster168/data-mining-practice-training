"""
Курсовий проект, частина 1. Завдання 5 — аналіз продажів за допомогою groupby().
Парний варіант (мій, 16):
  1) автомобілі якої марки принесли найбільший прибуток (лише Type == 'car');
  2) яка форма торгівлі (online / offline) найбільш прибуткова (усі продажі).
Непарний варіант:
  1) мотоцикли якої марки принесли найбільший прибуток (лише Type == 'bike');
  2) яка форма торгівлі найменш прибуткова.
Прибуток тут — стовпець Income (виручка = Price · Qty).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from kp_common import VARIANTS, COLORS, Log, dirs  # noqa: E402


def leaders(series, largest=True):
    """Усі лідери — на випадок рівності значень idxmax() повернув би лише першого."""
    target = series.max() if largest else series.min()
    return list(series[series == target].index), target


def solve(EVEN, tag, name):
    HERE, RES, IMG = dirs(__file__, tag)
    log = Log()
    df = pd.read_csv(HERE / "5.csv")
    log(f"Варіант: {name}; {df.shape[0]} продажів")
    log("Перевірка Income = Price · Qty: " + ("так" if (df.Price * df.Qty == df.Income).all() else "ні"))

    kind = "car" if EVEN else "bike"
    by_make = df[df.Type == kind].groupby("Make")["Income"].sum().sort_values(ascending=False)
    log(f"\n1) Прибуток за марками ({'автомобілі' if EVEN else 'мотоцикли'}):\n" + by_make.to_string())
    makes, value = leaders(by_make)
    if len(makes) > 1:
        log(f"Найбільший прибуток — РІВНІСТЬ: {', '.join(makes)} по {value}")
    else:
        log(f"Найбільший прибуток: {makes[0]} ({value})")

    by_shop = df.groupby("Shop")["Income"].agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
    log("\n2) Прибуток за формою торгівлі:\n" + by_shop.to_string())
    shops, value = leaders(by_shop["sum"], largest=EVEN)
    log(f"{'Найбільш' if EVEN else 'Найменш'} прибуткова форма торгівлі: {', '.join(shops)} ({value})")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.bar(by_make.index, by_make.values, color=[COLORS[1] if m in makes else COLORS[0] for m in by_make.index])
    a1.set_title(f"Прибуток від {'автомобілів' if EVEN else 'мотоциклів'} за марками")
    a2.bar(by_shop.index, by_shop["sum"], color=[COLORS[1] if s in shops else COLORS[0] for s in by_shop.index])
    a2.set_title("Прибуток за формою торгівлі")
    for ax in (a1, a2):
        ax.set_ylabel("Income")
        ax.grid(axis="x", visible=False)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():,.0f}".replace(",", " "), (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(IMG / "groupby.png", bbox_inches="tight")
    log.save(RES / "protocol.txt")


if __name__ == "__main__":
    for even, tag, name in VARIANTS:
        print(f"\n######## {name} варіант ########")
        solve(even, tag, name)
