import numpy as np
import matplotlib.pyplot as plt

T = 1
t = np.linspace(-2, 2, 1000)
x = np.where((t >= 0) & (t < T), t/T, 0)

plt.figure(figsize=(10, 4))
plt.plot(t, x, label='Пилообразний імпульс')
plt.title('Графік пилообразного імпульсу')
plt.xlabel('Час')
plt.ylabel('Амплітуда')
plt.grid(True)
plt.legend()
plt.show()

tau = np.linspace(-2, 2, 1000)
R = (T/3) + (tau/2)

plt.figure(figsize=(10, 4))
plt.plot(tau, R, label='Автокореляційна функція')
plt.title('Автокореляційна функція пилообразного імпульсу')
plt.xlabel('Затримка (τ)')
plt.ylabel('Значення автокореляції')
plt.grid(True)
plt.legend()
plt.show()
