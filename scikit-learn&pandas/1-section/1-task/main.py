"""
Курсовий проект, частина 1. Завдання 1 — видалення рядків із дублюванням.
Парний варіант (мій, 16): видаляються ПОВНІ дублікати (збігаються всі стовпці).
Непарний варіант: дублікати за значеннями у ПЕРШИХ ДВОХ стовпцях.
Перше входження рядка залишається, видаляються лише його повтори.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
from kp_common import VARIANTS, Log, dirs  # noqa: E402


def solve(EVEN, tag, name):
    HERE, RES, IMG = dirs(__file__, tag)
    log = Log()
    df = pd.read_csv(HERE / "1.csv")
    criterion = "повне дублювання" if EVEN else "перші два стовпці"
    log(f"Варіант: {name}; критерій — {criterion}; вхідні дані: {df.shape[0]} рядків, {list(df.columns)}")

    # Парний варіант — повне дублювання (subset=None), непарний — перші два стовпці
    subset = None if EVEN else list(df.columns[:2])
    dup_mask = df.duplicated(subset=subset, keep="first")
    log(f"Знайдено дублікатів: {int(dup_mask.sum())}")
    log("Рядки-дублікати (номер рядка у файлі = індекс + 2):")
    log(df[dup_mask].to_string())

    # Рядки з Param1 = Param2 = 14 мають різні Param3: повними дублікатами вони не є,
    # тому в парному варіанті залишаються, а в непарному видаляються (крім першого)
    if EVEN:
        log("\nРядки з Param1 = Param2 = 14 мають різні Param3 — повними дублікатами не є, залишаються")
    else:
        log("\nРядки з Param1 = Param2 = 14 видалено, хоча Param3 у них різні (залишився перший, Param3 = 20)")

    clean = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    log(f"\nПісля видалення: {clean.shape[0]} рядків")
    clean.to_csv(RES / "1_without_duplicates.csv", index=False)
    log.save(RES / "protocol.txt")


if __name__ == "__main__":
    for even, tag, name in VARIANTS:
        print(f"\n######## {name} варіант ########")
        solve(even, tag, name)
