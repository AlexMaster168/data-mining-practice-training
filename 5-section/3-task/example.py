import numpy as np
import matplotlib.pyplot as plt


def circular_roll(y, x):
    N = len(x)
    roll = np.zeros(N)
    Dx = np.var(x)
    Dy = np.var(y)
    v = 1 / (Dx * Dy) ** 0.5
    Mx = np.mean(x)
    My = np.mean(y)
    Mxy = Mx * My
    f = np.zeros(N)
    f = y
    for k in range(N):
        roll[k] = np.sum(x * f)
        y0 = f[N - 1]
        for n in range(1, N):
            f[N - n] = f[N - n - 1]
        f[0] = y0
    return ((roll / N) - Mxy) * v


if __name__ == '__main__':
    N = 1000
    x = np.linspace(1, N, N, True)
    n = len(x)
    y1 = np.zeros(n)
    y2 = np.zeros(n)

    y1[:200] = 1
    y2[300:500] = 1

    roll = circular_roll(y1, y2)
    m = len(roll)
    print(m)

    plt.figure()
    plt.rc('font', size=9)
    plt.rcParams['font.family'] = 'Times New Roman'

    plt.subplot(3, 1, 1)
    plt.plot(x, y1, 'b-', label='Y1 = y1(t)')
    plt.ylabel('y1(t)')
    plt.legend()
    plt.grid()

    plt.subplot(3, 1, 2)
    plt.plot(x, y2, 'g-', label='Y2 = y2(t)')
    plt.ylabel('y2(t)')
    plt.legend()
    plt.grid()

    plt.subplot(3, 1, 3)
    plt.plot(x, roll, 'm-', label='Кругова згортка')
    plt.legend()
    plt.xlabel('Час, t')
    plt.ylabel('K(Y1,Y2)')
    plt.grid()
    plt.show()
