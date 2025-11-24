import numpy as np
import matplotlib.pyplot as plt


def triangular_pulse(t):
    return np.where(np.abs(t) < 1, 1 - np.abs(t), 0)


def autocorrelation(signal):
    N = len(signal)
    autocorr = np.correlate(signal, signal, mode='full')
    return autocorr[N - 1:]


t = np.linspace(-10, 10, 200)

triangular_signal = triangular_pulse(t)

acf_triangular = autocorrelation(triangular_signal)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(t, triangular_signal, label='Трикутний імпульс')
plt.title('Трикутний імпульс')
plt.xlabel('Час')
plt.ylabel('Амплітуда')
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(t, acf_triangular, label='Автокореляційна функція')
plt.title('Автокореляційна функція для трикутного імпульсу')
plt.xlabel('Зсув часу')
plt.ylabel('Амплітуда')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
