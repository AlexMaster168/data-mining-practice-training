import numpy as np
import matplotlib.pyplot as plt

A = 1
T = 1

t = np.linspace(-2, 2, 1000)
x = np.where((t >= 0) & (t <= T), A, 0)
R = np.correlate(x, x, mode='full') / len(x)
tau = np.linspace(-2, 2, len(R))
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(t, x, 'b-')
plt.title('Прямокутний імпульс')
plt.xlabel('Час')
plt.ylabel('Амплітуда')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(tau, R, 'r-')
plt.title('Автокореляційна функція')
plt.xlabel('Затримка (τ)')
plt.ylabel('Автокореляція')
plt.grid(True)

plt.tight_layout()
plt.show()
