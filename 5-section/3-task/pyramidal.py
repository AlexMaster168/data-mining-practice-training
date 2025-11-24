import numpy as np
import matplotlib.pyplot as plt

T = 1
t = np.linspace(-2, 2, 1000)
x = np.where((t >= -T/2) & (t < T/2), 1 - 2 * np.abs(t) / T, 0)

plt.figure(figsize=(10, 4))
plt.plot(t, x, label='Пирамидалний імпульс')
plt.title('Графік пирамидалного імпульсу')
plt.xlabel('Час')
plt.ylabel('Амплітуда')
plt.grid(True)
plt.legend()
plt.show()


def autocorrelation_triangular(tau, T):
    R = np.zeros_like(tau)
    for i, t in enumerate(tau):
        if -T / 2 <= t < T / 2:
            integral = T * (1 - 2 * np.abs(t)) - T * (t ** 2) / 3
            R[i] = integral / (T ** 3 / 3)

    return R


tau = np.linspace(-2, 2, 1000)
R = autocorrelation_triangular(tau, T)

plt.figure(figsize=(10, 4))
plt.plot(tau, R, label='Автокореляційна функція')
plt.title('Автокореляційна функція пирамидалного імпульсу')
plt.xlabel('Затримка (τ)')
plt.ylabel('Значення автокореляції')
plt.grid(True)
plt.legend()
plt.show()
