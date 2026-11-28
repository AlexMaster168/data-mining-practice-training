"""Спільні налаштування для завдань курсового проекту, частина 1 (pandas)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # графіки зберігаються у файли
import matplotlib.pyplot as plt  # noqa: E402

# Розв'язуються обидва варіанти завдання: парний (мій — 16) і непарний.
VARIANTS = [(True, "even", "парний"), (False, "odd", "непарний")]
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "figure.dpi": 110, "legend.frameon": False})
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass


def dirs(script_file, tag):
    """Каталоги results/<tag> та images/<tag> (tag = even | odd) поруч зі скриптом."""
    here = Path(script_file).resolve().parent
    res, img = here / "results" / tag, here / "images" / tag
    res.mkdir(parents=True, exist_ok=True)
    img.mkdir(parents=True, exist_ok=True)
    return here, res, img


class Log:
    """Друкує в консоль і накопичує протокол для збереження у файл."""

    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s)
        self.lines.append(str(s))

    def save(self, path):
        Path(path).write_text("\n".join(self.lines), encoding="utf-8")
