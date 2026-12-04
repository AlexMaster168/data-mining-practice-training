"""Спільна модель сигналу для завдань розділу 3 (Лістинг 3.6)."""
import numpy as np

SAMPLES_PER_SECOND = 40000
SECONDS = 1
NS = int(SAMPLES_PER_SECOND * SECONDS)


def task_params(GN, SN):
    A = 20 - GN
    F = np.array([260.0, 330.0, 392.0])
    F[0] += (10 + SN) * 0.15
    F[1] += (15 + SN) * 0.1
    F[2] += (35 - SN) * 0.2
    return A, F


def make_signal(GN, SN, koef_noise):
    """Ідеальна модель y(t) = A·[cos(2πf0t) + cos(2πf1t) + cos(2πf2t)] та сигнал+шум
    з рівномірним шумом ±noise_level, noise_level = A·koef_noise, seed = 78363 + GN."""
    A, F = task_params(GN, SN)
    t = np.arange(NS) / SAMPLES_PER_SECOND
    y = A * np.sum(np.cos(2 * np.pi * F[:, None] * t[None, :]), axis=0)
    noise_level = A * koef_noise
    np.random.seed(78363 + GN)
    y_noise = y + np.random.uniform(-noise_level, noise_level, NS)
    return t, y, y_noise, A, F, noise_level


def deviation(y, y_est, y_noise):
    """Алгоритм 3.2: СКВ відхилень та відносне відхилення δy = σ[Δy] / max|y_noise|."""
    sigma = np.std(y - y_est)
    return sigma, sigma / np.max(np.abs(y_noise))
