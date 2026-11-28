"""
Завдання 5.2 — те саме, що 5.1, але ПВЧ нормально розподілені:
математичне очікування = SN, СКВ = GN.
ВИПРАВЛЕНО: у попередній версії замінна послідовність Z генерувалась рівномірним
розподілом, хоча Алгоритм 5.4 вимагає того самого закону розподілу, що й у X.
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
    print("------------------\nЗавдання 5.2\n------------------")
    print(f"Нормальний розподіл: M = {SN}, σ = {GN}")
    run(lambda n: np.random.normal(SN, GN, n),
        f"Завдання 5.2 — нормальні ПВЧ (M = {SN}, σ = {GN})",
        dm.out_dir(__file__, "images"), dm.out_dir(__file__, "results"), "5_2")
