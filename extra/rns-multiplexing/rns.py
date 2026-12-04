"""
Ядро моделі зі статті «Мультиплексний спосіб передавання даних в системах залишкових класів»
(Багачук Д.Г., Гаджиєв М.М., Назаренко О.А., Одегов М.А., Степанов Д.М.).

Позначення статті:
  RNS = [M1, ..., MN]                     — система взаємно простих модулів (1)
  V(RNS) = M1·M2·…·MN                     — ємність алфавіту (2)
  a_k = [R(k,1), ..., R(k,N)], R = k mod Mn — символ як кортеж залишків (3)-(4)
  B = W·T ≈ 1                             — база імпульсу (5)
  T_RNS = Mt·t1                           — тривалість кодової посилки в часовому ККЗ (6)
  dT = (Mt·t1 + T) / (Mt·t1) = 1 + k/Mt   — уповільнення через захисний інтервал, T = k·t1 (7)
  I = log2 V(RNS),  BR = I / (Mt·t1 + T)  — інформація на символ і швидкість (8)
  BR* = BR / (Mf·Mc)                      — швидкість на одне волокно й одне осердя (9)
"""
from math import gcd, log2, prod

import numpy as np


# ---------------------------------------------------------------- арифметика СЗК
def check_moduli(moduli):
    for i, a in enumerate(moduli):
        for b in moduli[i + 1:]:
            if gcd(a, b) != 1:
                raise ValueError(f"модулі {a} і {b} не взаємно прості")
    return list(moduli)


def capacity(moduli):
    """V(RNS) = добуток модулів (2)."""
    return prod(moduli)


def encode(k, moduli):
    """Символ k -> кортеж залишків (4)."""
    return [k % m for m in moduli]


def decode(residues, moduli):
    """Кортеж залишків -> k за китайською теоремою про залишки (CRT)."""
    V = capacity(moduli)
    k = 0
    for r, m in zip(residues, moduli):
        Mi = V // m
        k += r * Mi * pow(Mi, -1, m)  # pow(x, -1, m) — обернений за модулем
    return k % V


def one_hot(r, m):
    """Стан комплексного каналу залишку (ККЗ) по модулю m: активний рівно один із m підканалів."""
    v = np.zeros(m, dtype=int)
    v[r] = 1
    return v


def decode_kkz(state):
    """Дешифратор ККЗ: корисний код — лише коли активний один і тільки один підканал.
    Повертає (залишок, помилка). (0,…,0) — відмова ККЗ, ≥2 активних — параметрична відмова."""
    state = np.asarray(state)
    active = np.flatnonzero(state)
    if len(active) == 1:
        return int(active[0]), 0
    return None, 1


# ---------------------------------------------------------------- формули статті
def guard_slowdown(Mt, k):
    """(7): dT = 1 + k / Mt, де T = k·t1 — захисний інтервал у субтактах."""
    return 1 + k / Mt


def bit_rate(moduli, Mt, t1, T):
    """(8): BR = log2 V / (Mt·t1 + T) [біт/с], t1 і T у секундах."""
    return log2(capacity(moduli)) / (Mt * t1 + T)


# ---------------------------------------------------------------- моделі імпульсів
def gauss(t, t0, sigma, amp=1.0):
    return amp * np.exp(-0.5 * ((t - t0) / sigma) ** 2)


def sigma_for_width(T):
    """Гаусів імпульс, ефективна тривалість якого ≈ T: ±2σ = T, тобто σ = T/4."""
    return T / 4
