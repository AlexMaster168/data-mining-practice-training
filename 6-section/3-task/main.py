"""
Завдання 6.3 (підвищеної складності) — прогнозування динаміки криптовалют з різною
глибиною попередньої історії; перевірка прогнозу через місяць на нових даних.

Умови завдання на свіжому dataset CoinGecko (28.11.2025 … 27.11.2026):
  * «dataset зафіксовано на початок семестру» — використовуються дані до 31.08.2026;
  * «через місяць отримано нові дані» — вересень 2026 (30 днів) є перевірочною ділянкою;
  * додатково оцінюється горизонт 3 місяці (вересень–листопад 2026).
Метод: Алгоритм 6.2 (перебір частоти зрізу ФНЧ) + Алгоритм 6.1 (ФНЧ з доповненням
до парної функції + структурна ідентифікація на поліномах до N_DEG ступеня, моделі
будуються по відфільтрованому процесу, а найкраща обирається по контрольній ділянці реального).
Глибина історії: 60, 90, 180, 270 днів (більше безкоштовний API не дає). Параметр — ціна (price).
Для чесності результат порівнюється з наївним прогнозом «завтра = сьогодні».

ВИПРАВЛЕНО відносно Лістингу 6.9: частота зрізу у відліках спектра 2N-масиву дорівнює
f·2N/365 (у лістингу f·N/365, тобто реальна частота зрізу була вдвічі нижчою за задану);
час нормується до [0, 1] для стійкості МНК при високих ступенях поліномів.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm
import crypto as cr

warnings.simplefilter("ignore", np.exceptions.RankWarning)
IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")
FIX_DATE = pd.Timestamp("2026-08-31")
VERIFY_DAYS = 30
DEPTHS = [60, 90, 180, 270]
F_CUTOFFS = range(2, 61)       # циклів на рік
N_DEG = 6
PART = 11 / 13
COLUMN = "price"


def forecast(y_past, n_future):
    """Алгоритм 6.2: повертає прогноз, оцінку на історії, оптимальні f_cutoff і ступінь."""
    n = len(y_past)
    t = np.arange(n) / n
    t_fut = (n + np.arange(n_future)) / n
    best = (np.inf, None)
    for f_c in F_CUTOFFS:
        k = max(1, int(round(f_c * 2 * n / 365)))
        y_lf = dm.LF_trend(y_past, k)
        N1 = int(n * PART)
        # Алгоритм 6.1: вибір структури по контрольній ділянці реального процесу
        for deg in range(N_DEG + 1):
            a = np.polyfit(t[:N1], y_lf[:N1], deg)[::-1]
            d = np.std(y_past[N1:] - dm.get_polinom(a, t[N1:]))
            if d < best[0]:
                best = (d, (f_c, deg, k))
    f_c, deg, k = best[1]
    y_lf = dm.LF_trend(y_past, k)
    a = np.polyfit(t, y_lf, deg)[::-1]
    return dm.get_polinom(a, t_fut), dm.get_polinom(a, t), y_lf, f_c, deg


def rel_rmse(y, fc):
    return np.sqrt(np.mean((y - fc) ** 2)) / np.mean(y)


if __name__ == "__main__":
    print("------------------\nЗавдання 6.3\n------------------")
    rows = []
    store = {}
    for file, abbr, name in cr.COINS:
        s = cr.load_coin(file)[COLUMN].dropna()
        past_all, future_all = s[:FIX_DATE], s[FIX_DATE + pd.Timedelta(days=1):]
        future = future_all.iloc[:VERIFY_DAYS]
        y_fut, y_fut3 = future.values, future_all.values
        naive = np.full(len(y_fut), past_all.values[-1])
        naive3 = np.full(len(y_fut3), past_all.values[-1])
        for depth in DEPTHS:
            if len(past_all) < depth:
                continue
            y_past = past_all.values[-depth:]
            fc3, fit, y_lf, f_c, deg = forecast(y_past, len(y_fut3))
            fc = fc3[:VERIFY_DAYS]
            store[(abbr, depth)] = (past_all.index[-depth:], y_past, fit, future_all.index, y_fut3, fc3)
            rows.append({"криптовалюта": abbr, "глибина, днів": depth, "f_cutoff*, цикл/рік": f_c,
                         "ступінь n*": deg, "відн. СКВ прогнозу": rel_rmse(y_fut, fc),
                         "відн. СКВ наївного": rel_rmse(y_fut, naive),
                         "відн. СКВ 3 міс.": rel_rmse(y_fut3, fc3),
                         "відн. СКВ наївного 3 міс.": rel_rmse(y_fut3, naive3)})
        print(f"{abbr:6}: " + ", ".join(f"{r['глибина, днів']}д → {r['відн. СКВ прогнозу']:.3f}"
                                        for r in rows if r["криптовалюта"] == abbr))
    df = pd.DataFrame(rows)
    dm.save_table(df, RES / "table_6_3", floatfmt=".3g")

    best = df.loc[df.groupby("криптовалюта", sort=False)["відн. СКВ прогнозу"].idxmin()]
    better = best["відн. СКВ прогнозу"] < best["відн. СКВ наївного"]
    best = best.assign(**{"краще за наївний?": np.where(better, "так", "ні")})
    dm.save_table(best, RES / "table_6_3_best_depth", floatfmt=".3g")
    print("\nНайкраща глибина історії:\n", best.to_string(index=False))
    pivot = df.pivot(index="криптовалюта", columns="глибина, днів", values="відн. СКВ прогнозу")
    pivot = pivot.reindex([c[1] for c in cr.COINS])
    wins = pivot.idxmin(axis=1).value_counts().reindex(DEPTHS, fill_value=0)
    (RES / "depth_wins.txt").write_text(
        "Скільки разів кожна глибина виявилась найкращою: " +
        ", ".join(f"{d} днів — {w}" for d, w in wins.items()), encoding="utf-8")

    # Графіки прогнозу для BTC і ETH з усіма глибинами
    for abbr in ("BTC", "ETH", "SOL"):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        idx_all, y_all = None, None
        for depth, c in zip(DEPTHS, (dm.C_ORANGE, dm.C_AQUA, dm.C_VIOLET, dm.C_MAGENTA)):
            if (abbr, depth) not in store:
                continue
            idx_p, y_p, fit, idx_f, y_f, fc = store[(abbr, depth)]
            if idx_all is None or len(idx_p) > len(idx_all):
                idx_all, y_all = idx_p, y_p
            ax.plot(idx_f, fc, color=c, lw=2, ls="--", label=f"Прогноз, історія {depth} днів")
        ax.plot(idx_all[-180:], y_all[-180:], color=dm.C_BLUE, lw=1.3, label="Відома історія (до 31.08.2026)")
        ax.plot(idx_f, y_f, color=dm.INK, lw=1.6, label="Нові дані (вересень–листопад 2026)")
        ax.axvline(FIX_DATE, color=dm.AXIS, ls="--", lw=1)
        ax.axvline(FIX_DATE + pd.Timedelta(days=VERIFY_DAYS), color=dm.AXIS, ls=":", lw=1)
        lo, hi = np.percentile(np.concatenate([y_all, y_f]), [0, 100])
        ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.set_title(f"{abbr}: прогноз ціни при різній глибині історії (пунктир — межа перевірочного місяця)")
        ax.set_ylabel("Ціна, $")
        ax.legend(fontsize=8, loc="upper left")
        dm.save_fig(fig, IMG / f"6_3_forecast_{abbr}.png")

    # Підсумкова теплова карта: похибка прогнозу (послідовна шкала, один тон)
    fig, ax = plt.subplots(figsize=(7, 6))
    vals = pivot.values * 100
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
    im = ax.imshow(np.clip(vals, 0, 40), cmap=seq, aspect="auto")
    ax.set_xticks(range(len(DEPTHS)), [str(d) for d in DEPTHS])
    ax.set_yticks(range(len(pivot)), pivot.index)
    ax.grid(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, f"{vals[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if vals[i, j] > 20 else dm.INK)
    ax.set_xlabel("Глибина попередньої історії, днів")
    ax.set_title("Відносна СКВ прогнозу на вересень 2026, %")
    fig.colorbar(im, ax=ax, shrink=0.8, label="%, шкала обрізана на 40")
    dm.save_fig(fig, IMG / "6_3_error_heatmap.png")
