"""
Спільні утиліти для прикладів за книгою С. Николенко, А. Кадурин, Е. Архангельская
«Глубокое обучение. Погружение в мир нейронных сетей» (СПб.: Питер, 2018).

* стиль графіків і збереження результатів (images/, results/ поруч зі скриптом);
* фіксація seed, налаштування PyTorch на CPU;
* завантаження даних: MNIST, Fashion-MNIST (torchvision), корпус віршів Пушкіна та корпус
  російської класичної прози (HuggingFace) — у каталог data/ (не комітиться, качається автоматично).
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
PALETTE = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GREY, INK, INK2 = "#b4b4b4", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e7e7e7", "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.prop_cycle": matplotlib.cycler(color=PALETTE), "font.family": "DejaVu Sans",
})


class Task:
    """Каталоги результатів скрипта та протокол. Імена файлів мають префікс — ім'я скрипта."""

    def __init__(self, script_file):
        p = Path(script_file).resolve()
        self.name = p.stem
        self.img = p.parent / "images"
        self.res = p.parent / "results"
        self.img.mkdir(exist_ok=True)
        self.res.mkdir(exist_ok=True)
        self.lines = []

    def log(self, s=""):
        print(s, flush=True)
        self.lines.append(str(s))

    def save(self, fig, name):
        fig.tight_layout()
        fig.savefig(self.img / f"{self.name}_{name}.png", bbox_inches="tight")
        plt.close(fig)

    def table(self, df, name, fmt=".4g"):
        df.to_csv(self.res / f"{self.name}_{name}.csv", index=False, encoding="utf-8-sig")
        cols = [str(c).replace("|", r"\|") for c in df.columns]
        rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df.itertuples(index=False):
            cells = [format(v, fmt) if isinstance(v, (float, np.floating)) else str(v) for v in r]
            rows.append("| " + " | ".join(cells) + " |")
        (self.res / f"{self.name}_{name}.md").write_text("\n".join(rows), encoding="utf-8")

    def close(self):
        (self.res / f"{self.name}_protocol.txt").write_text("\n".join(self.lines), encoding="utf-8")


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(8)
    except ImportError:
        pass


# ------------------------------------------------------------------------------ дані
def _download(url, path):
    path = Path(path)
    if not path.exists():
        print(f"  завантаження {url} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "dl-coursework/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            path.write_bytes(r.read())
    return path


def mnist_numpy(fashion=False):
    """(X_train, y_train, X_test, y_test): X — float32 у [0, 1], форма (N, 784)."""
    from torchvision import datasets
    cls = datasets.FashionMNIST if fashion else datasets.MNIST
    tr = cls(DATA, train=True, download=True)
    te = cls(DATA, train=False, download=True)
    f = lambda d: (d.data.numpy().reshape(len(d.data), -1).astype(np.float32) / 255.0, d.targets.numpy())  # noqa: E731
    return (*f(tr), *f(te))


def mnist_tensors(fashion=False):
    """Тензори (N, 1, 28, 28) у [0, 1] і мітки — для PyTorch."""
    import torch
    Xtr, ytr, Xte, yte = mnist_numpy(fashion)
    t = lambda X: torch.from_numpy(X).view(-1, 1, 28, 28)  # noqa: E731
    return t(Xtr), torch.from_numpy(ytr).long(), t(Xte), torch.from_numpy(yte).long()


def pushkin_text():
    """Вірші О. С. Пушкіна (≈480 тис. символів), датасет abobster/pushkin (HuggingFace)."""
    p = _download("https://huggingface.co/datasets/abobster/pushkin/resolve/main/train.txt", DATA / "pushkin.txt")
    return p.read_text(encoding="utf-8")


def classic_prose():
    """Російська класична проза (Чехов, Толстой, ...), датасет ViliamVolosV/russian_classic_literature,
    частина validation (≈15 МБ). Повертає список (автор, текст)."""
    p = _download("https://huggingface.co/datasets/ViliamVolosV/russian_classic_literature/resolve/main/"
                  "validation_dataset.json", DATA / "classic_validation.json")
    raw = p.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        items = data if isinstance(data, list) else data.get("data", [])
    except json.JSONDecodeError:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    out = []
    for it in items:
        msgs = it.get("messages", [])
        user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        text = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
        author = user.split("автора")[-1].strip() if "автора" in user else "?"
        out.append((author, text.replace("\r", "")))
    return out
