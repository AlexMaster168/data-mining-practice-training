import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve


def get_polinom(a, t):
    return np.polyval(a[::-1], t)


def average_method(t, y):
    mid_t = np.mean(t)
    mid_y = np.mean(y)

    t_squared = np.mean(t ** 2)

    B = np.array([
        [1, mid_t, t_squared],
        [1, t[int(len(t) / 2)], t[int(len(t) / 2)] ** 2],
        [1, t[-1], t[-1] ** 2]
    ])

    C = np.array([mid_y, y[int(len(t) / 2)], y[-1]])

    A = solve(B, C)

    return A[::-1]


def least_squares_method(t, y):
    A = np.column_stack((np.ones_like(t), t, t ** 2))
    coeffs = solve(A.T @ A, A.T @ y)
    return coeffs[::-1]


if __name__ == '__main__':
    a = np.array([14, 0.042, 0.0066])
    print('Теоретичні коефіцієнти ідеальної моделі:')
    print(', '.join(['{:.5f}'.format(i) for i in a]))

    N = 100
    t = np.arange(1, N + 1)
    y = get_polinom(a, t)

    noise_levels = [0.1, 0.25, 0.5, 1.0]

    for noise_level in noise_levels:
        y_max = np.max(np.abs(y))
        sigma = y_max * noise_level / 3

        print("--------------")
        print(f" noise_level = {noise_level},   y_max = {y_max},    sigma = {sigma:.5f}")

        np.random.seed(7319014)
        noise = np.random.normal(0, sigma, size=N)
        y_exp = y + noise

        a_appr = least_squares_method(t, y_exp)
        print('МНК-оцінки коефіцієнтів (Метод найменших квадратів):')
        print(', '.join(['{:.5f}'.format(i) for i in a_appr]))

        a_average = average_method(t, y_exp)

        print('Метод середнього коефіцієнти:')
        print(', '.join(['{:.5f}'.format(i) for i in a_average]))

        d_a = np.abs((a - a_average) / a)

        print('Відносні похибки коефіцієнтів (Метод середнього)')
        print(', '.join(['{:.5f}'.format(i) for i in d_a]))

        y_appr = get_polinom(a_appr, t)
        dy = y - y_appr
        mid_dy = np.mean(dy)
        max_dy = np.max(np.abs(dy))
        disp_dy = np.var(dy)
        stdev_dy = np.sqrt(disp_dy)

        print('    Характеристики відхилення \n    ідентифікованої функції від ідеальної:')
        print(f"середнє відхилення = {mid_dy:.5f},    максимальне відхилення = {max_dy:.5f}")
        print(f"дисперсія відхилення = {disp_dy:.5f},   СКО (стандартне) відхилення = {stdev_dy:.5f}")

        plt.figure()
        plt.rc('font', size=9)
        plt.rcParams['font.family'] = 'Times New Roman'

        plt.plot(t, y, 'b-', linewidth=1.0, label='Ідеальна модель')
        plt.plot(t, y_exp, 'r--', linewidth=0.5, label='Зашумлені дані')
        plt.plot(t, y_appr, 'g-', linewidth=1.0, label='Ідентифікована модель (МНК)')
        plt.plot(t, get_polinom(a_average, t), 'm-', linewidth=1.0, label='Ідентифікована модель (середнє)')

        plt.xlabel('Значення аргументу t')
        plt.ylabel('Значення функцій y(t)')
        plt.legend()
        plt.grid(True)
        plt.title(f'Уровень шума: {noise_level}')
        plt.show()
