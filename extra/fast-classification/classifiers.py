"""
Швидкі алгоритми класифікації типу M-means зі статті Одегов М.А., Гаджиєв М.М., Буката Л.М., Глазунова Л.В.,
Кочеткова М.В. «Обґрунтування швидких алгоритмів класифікації на множинах Big Data за критеріями надійності
і продуктивності».

Задача дихотомії: класи A і B, D факторів. Навчання — лише середні та стандартні відхилення (один прохід, (4)).
  CenterClassifier       — центри класів, квадратична метрика зі спільним σ_d (5);
  AdaptiveMetric         — адаптивні метрики: σ_{A,d} і σ_{B,d} для кожного класу (10);
  AdaptiveRules          — адаптивні правила: межа R_d з рівними помилками 1-го і 2-го роду (11)/(14),
                           бінарна метрика (12), голосування по факторах (13) — лише порівняння, без множень;
  KNearest / KRandom     — K найближчих / K випадкових сусідів (для порівняння, як у табл. 2).
Мітки: 0 — клас A, 1 — клас B.
"""
import numpy as np


class RunningStats:
    """Однопрохідне оновлення середнього (4) і дисперсії (алгоритм Велфорда) — навчання за O(N), пам'ять O(D)."""

    def __init__(self, D):
        self.n, self.mean, self.m2 = 0, np.zeros(D), np.zeros(D)

    def update(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n           # f̄_{N+1} = f̄_N + (f_{N+1} − f̄_N)/(N+1)  — формула (4)
        self.m2 += d * (x - self.mean)

    @property
    def std(self):
        return np.sqrt(self.m2 / max(self.n - 1, 1))


def fit_stats(X):
    return X.mean(0), X.std(0, ddof=1)


class CenterClassifier:
    name = "Центрів класів"

    def fit(self, XA, XB):
        (self.ma, sa), (self.mb, sb) = fit_stats(XA), fit_stats(XB)
        self.w = 1 / (0.5 * (sa ** 2 + sb ** 2))       # спільне σ_d² для обох класів
        return self

    def predict(self, X):
        da = ((X - self.ma) ** 2 * self.w).sum(1)       # без кореня: квадрат еквівалентний для порівняння
        db = ((X - self.mb) ** 2 * self.w).sum(1)
        return (db < da).astype(int)


class AdaptiveMetric:
    name = "Адаптивних метрик"

    def fit(self, XA, XB):
        (self.ma, sa), (self.mb, sb) = fit_stats(XA), fit_stats(XB)
        self.wa, self.wb = 1 / sa ** 2, 1 / sb ** 2
        return self

    def predict(self, X):
        da = ((X - self.ma) ** 2 * self.wa).sum(1)
        db = ((X - self.mb) ** 2 * self.wb).sum(1)
        return (db < da).astype(int)


class AdaptiveRules:
    name = "Адаптивних правил"

    def fit(self, XA, XB):
        (ma, sa), (mb, sb) = fit_stats(XA), fit_stats(XB)
        self.R = ma + sa * (mb - ma) / (sa + sb)        # (11) і (14): та сама формула для обох випадків
        self.sign = mb > ma                             # S: чи лежить центр B праворуч від центру A
        return self

    def predict(self, X):
        votes_b = ((X > self.R) == self.sign).sum(1)    # бінарна метрика (12): лише порівняння
        D = X.shape[1]
        out = (votes_b > D - votes_b).astype(int)
        out[votes_b * 2 == D] = -1                      # нічия при парному D — «відмова від класифікації»
        return out


class AdaptiveRulesFallback(AdaptiveRules):
    """Як пропонують автори (розд. 5): при відмові адаптивних правил рішення приймає алгоритм адаптивних метрик."""
    name = "Адаптивних правил + метрики при відмові"

    def fit(self, XA, XB):
        super().fit(XA, XB)
        self.metric = AdaptiveMetric().fit(XA, XB)
        return self

    def predict(self, X):
        out = super().predict(X)
        tie = out == -1
        if tie.any():
            out[tie] = self.metric.predict(X[tie])
        return out


class AdaptiveMetricLogSigma(AdaptiveMetric):
    """Поправка (не зі статті): правдоподібність гаусіани містить ще й нормувальний множник 1/σ, тож до
    квадратичної метрики додається 2·Σ log σ_d (це гаусівський наївний Байєс). Без цього доданка клас
    з більшим σ систематично «притягує» об'єкти — звідси перекіс помилок метрики (10)."""
    name = "Адаптивних метрик + 2Σlog σ (поправка)"

    def fit(self, XA, XB):
        super().fit(XA, XB)
        self.ca, self.cb = -np.log(self.wa).sum(), -np.log(self.wb).sum()
        return self

    def predict(self, X):
        da = ((X - self.ma) ** 2 * self.wa).sum(1) + self.ca
        db = ((X - self.mb) ** 2 * self.wb).sum(1) + self.cb
        return (db < da).astype(int)


class KNearest:
    name = "K найближчих сусідів"

    def __init__(self, k=100, batch=200):
        self.k, self.batch = k, batch

    def fit(self, XA, XB):
        self.X = np.vstack([XA, XB])
        self.y = np.r_[np.zeros(len(XA)), np.ones(len(XB))]
        self.w = 1 / self.X.std(0) ** 2
        return self

    def predict(self, X):
        out = []
        for i in range(0, len(X), self.batch):
            d = (((X[i:i + self.batch, None, :] - self.X[None]) ** 2) * self.w).sum(2)
            idx = np.argpartition(d, self.k, axis=1)[:, :self.k]
            out.append((self.y[idx].mean(1) > 0.5).astype(int))
        return np.concatenate(out)


class KRandom:
    name = "K випадкових сусідів"

    def __init__(self, k=100, seed=0):
        self.k, self.rng = k, np.random.default_rng(seed)

    def fit(self, XA, XB):
        self.A = XA[self.rng.choice(len(XA), self.k, replace=False)]
        self.B = XB[self.rng.choice(len(XB), self.k, replace=False)]
        self.w = 1 / np.vstack([XA, XB]).std(0) ** 2
        return self

    def predict(self, X):
        da = (((X[:, None] - self.A[None]) ** 2) * self.w).sum(2).mean(1)  # середня відстань до K представників
        db = (((X[:, None] - self.B[None]) ** 2) * self.w).sum(2).mean(1)
        return (db < da).astype(int)


class BayesUniform:
    """Байєсівський оптимум для моделі з рис. 3: A ~ U[0,1]^D, B ~ U[0,2]^D (рівні апріорні ймовірності).
    p_A = 1 у кубі [0,1]^D, p_B = 2^{-D}: обираємо B, якщо хоча б один фактор > 1."""
    name = "Байєсівський оптимум (еталон)"

    def fit(self, XA, XB):
        return self

    def predict(self, X):
        return (X.max(1) > 1).astype(int)


OPS_PER_DECISION = {  # «конструктивна розмірність»: типові операції на одне рішення
    "K найближчих сусідів": "2N·D множень + вибір K",
    "K випадкових сусідів": "2K·D множень",
    "Центрів класів": "2D множень",
    "Адаптивних метрик": "2D множень",
    "Адаптивних правил": "D порівнянь",
    "Адаптивних правил + метрики при відмові": "D порівнянь (+2D множень при нічиїй)",
    "Адаптивних метрик + 2Σlog σ (поправка)": "2D множень",
    "Байєсівський оптимум (еталон)": "D порівнянь",
}
