"""
dm_library — спільна бібліотека функцій для індивідуальних завдань
навчального посібника «Задачі Data Mining та методи інтелектуального аналізу даних»
(Одегов М.А., Бабіч Ю.О., ДУІТЗ, 2024), Додаток А.

Функції перенесені з Додатку А посібника, переписані у векторизованому стилі NumPy
та виправлені там, де оригінал мав помилки (див. коментарі «ВИПРАВЛЕНО»).
Також тут зібрані спільні налаштування графіків, щоб усі завдання мали однаковий стиль.

Варіант студента: група GN = 2, номер у списку SN = 16.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib

try:  # кирилиця у консолі Windows
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

matplotlib.use("Agg")  # графіки зберігаються у файли, вікна не відкриваються
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Варіант
# ---------------------------------------------------------------------------
GN = 2   # номер навчальної групи
SN = 16  # номер студента у списку групи

# ---------------------------------------------------------------------------
# Стиль графіків (валідована категоріальна палітра, світла тема)
# ---------------------------------------------------------------------------
C_BLUE = "#257de0"     # 1 — ідеальна модель / основний ряд
C_ORANGE = "#f47230"   # 2 — оцінка / результат ідентифікації
C_AQUA = "#00b894"     # 3
C_YELLOW = "#f2a600"   # 4
C_MAGENTA = "#ee7fac"  # 5
C_GREEN = "#008a17"    # 6
C_VIOLET = "#6a4ce2"   # 7
C_RED = "#ec4647"      # 8
C_NOISE = "#b4b4b4"    # зашумлені дані — нейтральний сірий, щоб не сперечались з моделями
PALETTE = [C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA, C_GREEN, C_VIOLET, C_RED]

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "font.family": "DejaVu Sans",  # гарантовано має кирилицю
    })


setup_style()


def out_dir(script_file, name="images"):
    """Каталог для результатів поруч зі скриптом завдання (створюється автоматично)."""
    d = Path(script_file).resolve().parent / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  графік збережено: {Path(path).name}")


def df_to_markdown(df, floatfmt=".4g"):
    """Проста конвертація DataFrame у Markdown-таблицю (без залежності від tabulate)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return format(v, floatfmt)
        return str(v).replace("|", r"\|")
    cols = [str(c).replace("|", r"\|") for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def save_table(df, path_without_ext, floatfmt=".4g"):
    """Зберігає таблицю у CSV (для обробки) та Markdown (для README)."""
    p = Path(path_without_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    p.with_suffix(".md").write_text(df_to_markdown(df, floatfmt), encoding="utf-8")


# ---------------------------------------------------------------------------
# Розділ 1. Параметрична ідентифікація
# ---------------------------------------------------------------------------
def get_polinom(a, t):
    """Значення полінома a[0] + a[1]*t + ... + a[M-1]*t^(M-1) (індекс = ступінь)."""
    t = np.asarray(t, dtype=float)
    return np.polyval(np.asarray(a, dtype=float)[::-1], t)


def exp_model(a, b, t):
    """Модель експоненційного зростання (1.20): y = a + exp(b*t)."""
    return a + np.exp(b * np.asarray(t, dtype=float))


def deviation_stats(y_true, y_est):
    """Характеристики відхилення оцінки від ідеальної моделі (п. 1.4, Алгоритм 3.2)."""
    dy = np.asarray(y_true) - np.asarray(y_est)
    return {
        "mean": float(np.mean(dy)),
        "max_abs": float(np.max(np.abs(dy))),
        "var": float(np.var(dy)),
        "std": float(np.std(dy)),
    }


# ---------------------------------------------------------------------------
# Розділ 2. Структурна ідентифікація
# ---------------------------------------------------------------------------
def get_structure(polynomial_degree):
    """Словник структур {номер: [I0, I1, ..., In]} для повного перебору (табл. 2.3).
    Індекс у списку = ступінь аргументу. Номер моделі — двійкове число I_n...I_1 I_0."""
    n_bits = polynomial_degree + 1
    return {i: [(i >> j) & 1 for j in range(n_bits)] for i in range(2 ** n_bits)}


def get_matrix_LSM(t, y, n):
    """Матриця та вектор правих частин системи МНК для полінома n-го ступеня (1.11)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    V = np.vander(t, n + 1, increasing=True)  # стовпці t^0..t^n
    return V.T @ V, V.T @ y


def get_part_matrix_LSM(A0, B0, structure):
    """Проріджена підматриця МНК згідно структури моделі."""
    idx = np.flatnonzero(np.asarray(structure) == 1)
    return A0[np.ix_(idx, idx)], B0[idx]


def coefficient_shift(coeff, structure):
    """Розставляє коефіцієнти за ступенями: (3.5, 4.6), [0,1,1,0] -> [0, 3.5, 4.6, 0]."""
    structure = np.asarray(structure)
    a = np.zeros(len(structure))
    a[structure == 1] = coeff
    return a


def fit_structure(t, y, structure):
    """МНК-оцінка коефіцієнтів моделі заданої структури."""
    n = len(structure) - 1
    A0, B0 = get_matrix_LSM(t, y, n)
    A, B = get_part_matrix_LSM(A0, B0, structure)
    return coefficient_shift(np.linalg.solve(A, B), structure)


def structure_identification(t, y, n, part=0.6):
    """Структурна ідентифікація на класі поліномів ступеня 0..n (Алгоритм 2.1, табл. 2.2).
    Повертає: СКВ найкращої моделі по всій вибірці, коефіцієнти, оптимальний ступінь, y_opt."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    N1 = int(len(t) * part)
    t1, y1, t2, y2 = t[:N1], y[:N1], t[N1:], y[N1:]
    best_var, n_opt = np.inf, 0
    for k in range(n + 1):
        a = np.polyfit(t1, y1, k)[::-1]
        d = np.var(y2 - get_polinom(a, t2))
        if d < best_var:
            best_var, n_opt = d, k
    a = np.polyfit(t, y, n_opt)[::-1]
    y_opt = get_polinom(a, t)
    return float(np.std(y - y_opt)), a, n_opt, y_opt


def structure_identification_full(t, y, n, part=0.6, verbose=False):
    """Те ж саме з повним перебором 2^(n+1)-1 структур (Алгоритм 2.4, Лістинг 2.4)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    N1 = int(len(t) * part)
    structures = get_structure(n)
    A0, B0 = get_matrix_LSM(t[:N1], y[:N1], n)
    dy_opt, model_opt = np.inf, 1
    for model in range(1, len(structures)):
        A, B = get_part_matrix_LSM(A0, B0, structures[model])
        a = coefficient_shift(np.linalg.solve(A, B), structures[model])
        dy = np.var(get_polinom(a, t[N1:]) - y[N1:])
        if dy < dy_opt:
            dy_opt, model_opt = dy, model
            if verbose:
                print(f"Deviation = {dy_opt:0.7e};  Structure {structures[model]}")
    a = fit_structure(t, y, structures[model_opt])
    return float(dy_opt), a, structures[model_opt], get_polinom(a, t)


def structure_ident_LFF(t, y_real, y_LFF, n, part=0.6):
    """Структурна ідентифікація: моделі будуються по відфільтрованому ФНЧ процесу y_LFF,
    а найкраща обирається по контрольній вибірці реального процесу y_real (Алгоритм 6.1)."""
    t = np.asarray(t, dtype=float)
    N1 = int(len(t) * part)
    best, n_opt = np.inf, 0
    for k in range(n + 1):
        a = np.polyfit(t[:N1], y_LFF[:N1], k)[::-1]
        d = np.var(y_real[N1:] - get_polinom(a, t[N1:]))
        if d < best:
            best, n_opt = d, k
    a = np.polyfit(t, y_LFF, n_opt)[::-1]
    y_opt = get_polinom(a, t)
    return float(np.std(y_real - y_opt)), a, n_opt, y_opt


# ---------------------------------------------------------------------------
# Розділи 3–4. Спектральний аналіз, фільтрація, декомпозиція
# ---------------------------------------------------------------------------
def fft_band_filter(y, fs, f_low=None, f_high=None, notches=()):
    """Частотна фільтрація у просторі ДПФ (п. 3.3, Лістинг 3.4/3.5 через rfft):
    f_high — частота зрізу ФНЧ (все вище обнуляється), f_low — частота зрізу ФВЧ
    (все нижче обнуляється), notches — список смуг (f1, f2) режекторних фільтрів."""
    N = len(y)
    sp = np.fft.rfft(y)
    f = np.fft.rfftfreq(N, d=1.0 / fs)
    mask = np.ones_like(f, dtype=bool)
    if f_high is not None:
        mask &= f <= f_high
    if f_low is not None:
        mask &= f >= f_low
    for f1, f2 in notches:
        mask &= ~((f > f1) & (f < f2))
    sp[~mask] = 0
    return np.fft.irfft(sp, n=N)


def even_extension(y):
    """Доповнення функції до парної (п. 4.3): [y, y[::-1]] довжиною 2N."""
    return np.concatenate([y, y[::-1]])


def LF_trend(y, cutoff):
    """Виділення низькочастотної складової з доповненням до парної функції.
    cutoff — частота зрізу ФНЧ у відліках спектра rfft подвоєного масиву.
    ВИПРАВЛЕНО: в оригіналі sp[cutoff:-cutoff] = 0 для rfft залишав найвищі частоти."""
    N = len(y)
    sp = np.fft.rfft(even_extension(np.asarray(y, dtype=float)))
    sp[max(int(cutoff), 1):] = 0
    return np.fft.irfft(sp, n=2 * N)[:N]


def derivative(g, t, n):
    """n-та похідна різницевою схемою (масив коротшає на n елементів)."""
    T = np.max(t) - np.min(t)
    for _ in range(n):
        N1 = len(g) - 1
        g = np.diff(g) * N1 / T
    return g


def antiderivative(g, t, n):
    """n-кратне інтегрування методом прямокутників із відніманням середнього (Алгоритм 4.3)."""
    T = np.max(t) - np.min(t)
    for _ in range(n):
        N = len(g)
        y = np.concatenate([[0.0], np.cumsum(g[1:])]) * T / N
        g = y - np.mean(y)
    return g


def deriv_antideriv(g, t, n):
    """Алгоритм диференціювання–інтегрування: оцінка суми гармонійних компонент (КГК)."""
    return antiderivative(derivative(np.asarray(g, dtype=float), t, n), t, n)


# ---------------------------------------------------------------------------
# Розділ 5. Кореляційний аналіз
# ---------------------------------------------------------------------------
def corr_coeff(x, y):
    """Коефіцієнт кореляції Пірсона (5.12)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    cov = np.mean(x * y) - np.mean(x) * np.mean(y)
    return cov / np.sqrt(np.var(x) * np.var(y))


def circular_roll(y, x):
    """Нормована кореляційна функція через кругову дискретну згортку (Алгоритм 5.2).
    ВИПРАВЛЕНО: оригінал змінював вхідний масив y «на місці»."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    N = len(x)
    v = 1.0 / np.sqrt(np.var(x) * np.var(y))
    roll = np.array([np.sum(x * np.roll(y, k)) for k in range(N)])
    return (roll / N - np.mean(x) * np.mean(y)) * v


def furie_roll(x, y):
    """Те ж саме через ШПФ (Алгоритм 5.3). ВИПРАВЛЕНО: для кореляції потрібне
    комплексне спряження одного зі спектрів (в оригіналі обчислювалась згортка)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    N = len(x)
    v = 1.0 / np.sqrt(np.var(x) * np.var(y))
    roll = np.fft.irfft(np.conj(np.fft.rfft(x)) * np.fft.rfft(y), n=N)
    return (roll / N - np.mean(x) * np.mean(y)) * v


# ---------------------------------------------------------------------------
# Розділ 6. Зчитування dataset
# ---------------------------------------------------------------------------
def changing_types(column_name, data, if_need_reverse=True):
    """Перетворення стовпця DataFrame у масив float (Лістинг 6.2).
    Розуміє формати '$ 42,196', '1.5e9', порожні значення (-> NaN)."""
    s = data[column_name].astype(str).str.replace("$", "", regex=False)
    s = s.str.replace(" ", "", regex=False).str.strip()
    # якщо кома — роздільник тисяч (більше однієї або є крапка) — прибираємо, інакше це десяткова
    s = s.where(~s.str.contains(r"\d,\d{3}"), s.str.replace(",", "", regex=False))
    s = s.str.replace(",", ".", regex=False)
    y = np.asarray(pd_to_numeric(s), dtype=float)
    return y[::-1] if if_need_reverse else y


def pd_to_numeric(s):
    import pandas as pd
    return pd.to_numeric(s, errors="coerce")
