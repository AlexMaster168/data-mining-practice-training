"""
Курсовий проект, частина 1. Завдання 3 — дослідження монотонності та інтерполяція двох рядів
(парний варіант — файл 3_Even_Парний.csv, непарний — 3_Odd_Непарний.csv).

Найкращий метод інтерполяції обирається не «на око», а перевіркою на відомих точках:
кожна внутрішня відома точка по черзі прибирається, відновлюється методом інтерполяції
і порівнюється з істинним значенням (leave-one-out). Перемагає метод із найменшою похибкою.
Для другого ряду додатково перевірено інтерполяцію в логарифмічному масштабі —
ряд схожий на експоненту, а логарифм експоненти — пряма.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from kp_common import VARIANTS, COLORS, Log, dirs  # noqa: E402

METHODS = {"linear": {}, "quadratic": {}, "cubic": {}, "pchip": {}, "akima": {},
           "spline (k=3)": {"method": "spline", "order": 3}, "log-linear": None}


def interpolate(s, name):
    if name == "log-linear":  # лінійна інтерполяція логарифма — точна для експоненти
        return np.exp(np.log(s).interpolate("linear"))
    kw = METHODS[name] or {}
    return s.interpolate(**(kw or {"method": name}))


def loo_error(s, name):
    known = s.dropna().index[1:-1]  # лише внутрішні точки (інтерполяція, не екстраполяція)
    errs = []
    for i in known:
        t = s.copy()
        t[i] = np.nan
        errs.append(interpolate(t, name)[i] - s[i])
    return float(np.sqrt(np.mean(np.square(errs))))


def analyse(df, col, log, allow_log):
    s = df[col]
    log(f"\n=== {col} ===")
    log(f"Пропуски в рядках: {list(s[s.isna()].index)}")
    known = s.dropna()
    log(f"Монотонно зростає (по наявних значеннях): {known.is_monotonic_increasing}; "
        f"спадає: {known.is_monotonic_decreasing}")
    d = known.diff().dropna()
    log(f"Перші різниці: від {d.min():.4g} до {d.max():.4g}"
        + (" — сталі, ряд лінійний" if np.allclose(d, d.iloc[0]) else ""))
    if allow_log and (known > 0).all():
        r = (known / known.shift()).dropna()
        log(f"Відношення сусідніх: від {r.min():.4f} до {r.max():.4f}"
            + (" — сталі, ряд експоненційний" if np.allclose(r, r.iloc[0], rtol=1e-6) else ""))
    names = [m for m in METHODS if allow_log or m != "log-linear"]
    errors = {m: loo_error(s, m) for m in names}
    log("RMSE відновлення відомих точок (leave-one-out):")
    for m, e in sorted(errors.items(), key=lambda kv: kv[1]):
        log(f"  {m:13s} {e:.3e}")
    best = min(errors, key=errors.get)
    log(f"Найкращий метод: {best}")
    return best, errors


def plot(df, col, best, errors, path):
    s = df[col]
    x = df.index
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(x, s, "o-", color=COLORS[0], ms=5, label="вихідні дані (з пропусками)")
    filled = interpolate(s, best)
    miss = s.isna()
    a1.plot(x[miss], filled[miss], "s", ms=8, mfc="none", mec=COLORS[1], mew=2,
            label=f"інтерпольовано: {best}")
    a1.set_xlabel("номер рядка")
    a1.set_ylabel(col)
    a1.set_title(f"{col}: дані та інтерпольовані значення")
    a1.legend(fontsize=8)
    e = pd.Series(errors).sort_values()
    a2.barh(e.index[::-1], e.values[::-1], color=[COLORS[1] if m == best else "#b4b4b4" for m in e.index[::-1]])
    a2.set_xscale("log")
    a2.set_xlabel("RMSE leave-one-out (лог. шкала)")
    a2.set_title("Порівняння методів інтерполяції")
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return filled


def solve(EVEN, tag, name):
    HERE, RES, IMG = dirs(__file__, tag)
    log = Log()
    FILE = "3_Even_Парний.csv" if EVEN else "3_Odd_Непарний.csv"
    df = pd.read_csv(HERE / FILE)
    log(f"Файл {FILE}: {df.shape[0]} рядків, ряди {list(df.columns)}")
    result = df.copy()
    for i, col in enumerate(df.columns):
        # log-linear має сенс лише для додатного ряду (логарифм від'ємних чисел не визначений)
        best, errors = analyse(df, col, log, allow_log=(i == 1 and bool((df[col].dropna() > 0).all())))
        result[col] = plot(df, col, best, errors, IMG / f"{col}.png")
    result.to_csv(RES / "3_interpolated.csv", index=False)
    log("\nІнтерпольовані значення:")
    log(result[df.isna().any(axis=1)].to_string())
    log.save(RES / "protocol.txt")


if __name__ == "__main__":
    for even, tag, name in VARIANTS:
        print(f"\n######## {name} варіант ########")
        solve(even, tag, name)
