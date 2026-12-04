"""
Завдання 6.2 — кореляційна матриця характеристики «загальний обсяг» (total_volume,
обсяг торгів за добу) для 10 криптовалют за останній рік, за формою табл. 6.4.
Дані — свіжий dataset CoinGecko (28.11.2025 … 27.11.2026).
Додатково: порівняння з матрицею капіталізації із Завдання 6.1.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm
import crypto as cr

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")

if __name__ == "__main__":
    print("------------------\nЗавдання 6.2\n------------------")
    panel = cr.last_year(cr.load_panel("total_volume"))
    print(f"Період: {panel.index.min().date()} … {panel.index.max().date()}")
    M = cr.corr_matrix(panel)
    print(M.round(3).to_string())
    M.round(4).reset_index(names="").to_csv(RES / "corr_total_volume.csv", index=False, encoding="utf-8-sig")
    (RES / "corr_total_volume.md").write_text(cr.corr_table_markdown(M), encoding="utf-8")
    cr.plot_heatmap(M, "Обсяг торгів: 28.11.2025 – 27.11.2026",
                    IMG / "6_2_corr_total_volume.png")
    cr.plot_small_multiples(panel / 1e9, "млрд $", "Загальний обсяг торгів за добу, останній рік (лог. шкала)",
                            IMG / "6_2_total_volume_series.png")

    il = np.tril_indices(10, -1)
    vals = M.values[il]
    n_high, n_low = int(np.sum(vals > cr.HIGH)), int(np.sum(np.abs(vals) < cr.LOW))
    Mc = cr.corr_matrix(cr.last_year(cr.load_panel("market_cap")))
    lines = [f"Високих кореляцій (R > {cr.HIGH}): {n_high}; низьких (|R| < {cr.LOW}): {n_low}",
             f"Середній R по парах: обсяг {vals.mean():.3f}, капіталізація {Mc.values[il].mean():.3f}"]
    pairs = sorted(zip(vals, [f"{M.columns[i]}–{M.columns[j]}" for i, j in zip(*il)]), reverse=True)
    lines.append("Найвищі: " + ", ".join(f"{p} {v:.3f}" for v, p in pairs[:6]))
    lines.append("Найнижчі: " + ", ".join(f"{p} {v:.3f}" for v, p in pairs[-6:]))
    (RES / "summary_total_volume.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(Mc.values[il], vals, s=42, color=dm.C_BLUE, edgecolor="white", linewidth=1.5)
    ax.plot([-0.5, 1], [-0.5, 1], ls="--", color=dm.INK_2, lw=1)
    ax.set_xlabel("R пари за капіталізацією (6.1)")
    ax.set_ylabel("R пари за обсягом торгів (6.2)")
    ax.set_title("Кореляції пар: капіталізація vs обсяг")
    dm.save_fig(fig, IMG / "6_2_vs_6_1_scatter.png")
    pd.DataFrame({"пара": [f"{M.columns[i]}–{M.columns[j]}" for i, j in zip(*il)],
                  "R обсяг": vals, "R капіталізація": Mc.values[il]}).to_csv(
        RES / "pairs_volume_vs_cap.csv", index=False, encoding="utf-8-sig")
