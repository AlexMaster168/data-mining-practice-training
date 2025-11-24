import numpy as np
import matplotlib.pyplot as plt


def triangular_pulse(t, T):
    return np.where(np.abs(t) < T / 2, 1 - 2 * np.abs(t) / T, 0)


def autocorrelation(signal):
    correlation = np.correlate(signal, signal, mode='full')
    return correlation[len(correlation) // 2:]


T = 10
t = np.linspace(-20, 20, 1000)
x = triangular_pulse(t, T)

R = autocorrelation(x)

plt.figure(figsize=(10, 5))

plt.subplot(2, 1, 1)
plt.plot(t, x, color='b', label='Трикутний імпульс')
plt.title('Трикутний імпульс')
plt.xlabel('t')
plt.ylabel('x(t)')
plt.grid(True)
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(t, R, color='r', label='Автокореляційна функція')
plt.title('Автокореляційна функція трикутного імпульсу')
plt.xlabel('τ')
plt.ylabel('R(τ)')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
