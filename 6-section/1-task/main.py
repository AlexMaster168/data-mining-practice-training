"""
Завдання 6.1 — кореляційна матриця характеристики «рівень капіталізації» (market_cap)
для 10 криптовалют за останній рік спостереження, за формою табл. 6.4.
Дані — свіжий dataset CoinGecko (28.11.2025 … 27.11.2026, datasets/crypto_coins).

Додатково (верифікація методики): та сама процедура для характеристики «ціна»
на знімку dataset посібника (datasets/crypto_coins_2024) порівнюється з табл. 6.4,
а також порівнюється структура кореляцій капіталізації 2023–24 проти 2025–26.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import dm_library as dm
import crypto as cr

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")

# Табл. 6.4 посібника (ціна, нижній трикутник) — для перевірки методики
TABLE_6_4 = [
    [1.000],
    [0.973, 1.000],
    [0.073, 0.091, 1.000],
    [0.814, 0.875, 0.147, 1.000],
    [0.967, 0.922, 0.015, 0.796, 1.000],
    [0.973, 1.000, 0.090, 0.875, 0.922, 1.000],
    [0.421, 0.374, -0.033, 0.153, 0.388, 0.374, 1.000],
    [0.072, 0.056, 0.480, 0.016, 0.056, 0.055, 0.071, 1.000],
    [0.878, 0.897, 0.151, 0.888, 0.825, 0.896, 0.385, 0.071, 1.000],
    [0.898, 0.902, 0.161, 0.778, 0.897, 0.902, 0.336, 0.096, 0.795, 1.000],
]


def summary(M):
    cols = M.columns
    pairs = [(cols[i], cols[j], M.iloc[i, j]) for i in range(len(cols)) for j in range(i)]
    high = sorted([p for p in pairs if p[2] > cr.HIGH], key=lambda p: -p[2])
    low = sorted([p for p in pairs if abs(p[2]) < cr.LOW], key=lambda p: abs(p[2]))
    lowest = sorted(pairs, key=lambda p: abs(p[2]))[:6]
    mean_abs = {c: np.mean([abs(M.loc[c, o]) for o in cols if o != c]) for c in cols}
    return high, low, lowest, mean_abs


if __name__ == "__main__":
    print("------------------\nЗавдання 6.1\n------------------")
    panel = cr.last_year(cr.load_panel("market_cap"))
    print(f"Період: {panel.index.min().date()} … {panel.index.max().date()} ({len(panel)} днів)")
    M = cr.corr_matrix(panel)
    print(M.round(3).to_string())
    M.round(4).reset_index(names="").to_csv(RES / "corr_market_cap.csv", index=False, encoding="utf-8-sig")
    (RES / "corr_market_cap.md").write_text(cr.corr_table_markdown(M), encoding="utf-8")
    cr.plot_heatmap(M, "Капіталізація: 28.11.2025 – 27.11.2026", IMG / "6_1_corr_market_cap.png")
    cr.plot_small_multiples(panel / 1e9, "млрд $", "Рівень капіталізації за останній рік (лог. шкала)",
                            IMG / "6_1_market_cap_series.png")

    high, low, lowest, mean_abs = summary(M)
    lines = [f"Високих кореляцій (R > {cr.HIGH}): {len(high)}; низьких (|R| < {cr.LOW}): {len(low)}",
             "Найвищі: " + ", ".join(f"{a}–{b} {v:.3f}" for a, b, v in high[:6]),
             "Найнижчі: " + ", ".join(f"{a}–{b} {v:.3f}" for a, b, v in lowest),
             "Середня |R| з іншими: " + ", ".join(
                 f"{c} {v:.2f}" for c, v in sorted(mean_abs.items(), key=lambda kv: -kv[1]))]
    (RES / "summary_market_cap.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # Як змінилась структура кореляцій капіталізації: знімок посібника (2023–2024) проти свіжих даних
    M24 = cr.corr_matrix(cr.last_year(cr.load_panel("market_cap", cr.DATA_DIR_2024)))
    (RES / "corr_market_cap_2024.md").write_text(cr.corr_table_markdown(M24), encoding="utf-8")
    cr.plot_heatmap(M24, "Капіталізація: знімок посібника (04.2023–03.2024)", IMG / "6_1_corr_market_cap_2024.png")
    il = np.tril_indices(10, -1)
    shift = pd.DataFrame({"пара": [f"{M.columns[i]}–{M.columns[j]}" for i, j in zip(*il)],
                          "R 2023–24": M24.values[il], "R 2025–26": M.values[il]})
    shift["ΔR"] = shift["R 2025–26"] - shift["R 2023–24"]
    shift = shift.reindex(shift["ΔR"].abs().sort_values(ascending=False).index)
    dm.save_table(shift.head(10), RES / "corr_shift_top10", floatfmt=".3f")
    print(f"Середній R по парах: 2023–24 = {M24.values[il].mean():.3f}, 2025–26 = {M.values[il].mean():.3f}")

    # Верифікація методики: ціна на знімку посібника проти табл. 6.4
    price = cr.last_year(cr.load_panel("price", cr.DATA_DIR_2024))
    Mp = cr.corr_matrix(price)
    ref = np.full((10, 10), np.nan)
    for i, row in enumerate(TABLE_6_4):
        ref[i, :len(row)] = row
    diff = np.abs(np.tril(Mp.values) - np.nan_to_num(ref))[np.tril_indices(10, -1)]
    msg = (f"Верифікація по ціні (табл. 6.4): середня |ΔR| = {diff.mean():.3f}, max |ΔR| = {diff.max():.3f}")
    print(msg)
    (RES / "verification_price_vs_table_6_4.txt").write_text(
        msg + "\n\n" + cr.corr_table_markdown(Mp), encoding="utf-8")
    pd.DataFrame({"пара": [f"{Mp.columns[i]}–{Mp.columns[j]}" for i, j in zip(*np.tril_indices(10, -1))],
                  "R (наш розрахунок)": Mp.values[np.tril_indices(10, -1)],
                  "R (табл. 6.4)": ref[np.tril_indices(10, -1)]}).to_csv(
        RES / "verification_price_pairs.csv", index=False, encoding="utf-8-sig")
