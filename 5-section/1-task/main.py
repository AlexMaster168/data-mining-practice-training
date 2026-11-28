"""
Завдання 5.1 — залежність коефіцієнта кореляції R(X, Y) від долі α замінених елементів
(Алгоритм 5.4). X — рівномірно розподілені ПВЧ в інтервалі [−SN+GN, SN+GN],
N = 100 та N = 100000, α = 0…1 з кроком 0.01.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import dm_library as dm
from corr_experiment import run

GN, SN = dm.GN, dm.SN

if __name__ == "__main__":
    print("------------------\nЗавдання 5.1\n------------------")
    lo, hi = -SN + GN, SN + GN
    print(f"Рівномірний розподіл на [{lo}, {hi}]")
    run(lambda n: np.random.uniform(lo, hi, n),
        f"Завдання 5.1 — рівномірні ПВЧ на [{lo}, {hi}]",
        dm.out_dir(__file__, "images"), dm.out_dir(__file__, "results"), "5_1")
