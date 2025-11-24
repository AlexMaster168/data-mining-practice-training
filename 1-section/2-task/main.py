import numpy as np
import matplotlib.pyplot as plt


def get_polinom(a, b, t):
    return a + np.exp(b * t)


if __name__ == '__main__':
    a = 70
    b = 0.014
    print('Теоретичні коефіцієнти ідеальної моделі:')
    print(f'a = {a}, b = {b}')

    N = 100
    t = np.arange(0, N + 1, 1)
    y = get_polinom(a, b, t)

    noise_levels = [0.1, 0.15, 0.2, 0.25]

    for noise_level in noise_levels:
        y_max = abs(np.max(np.abs(y)) - a)
        sigma = noise_level * y_max / 3

        print("--------------")
        print(f" noise_level = {noise_level},   y_max = {y_max},    sigma = {sigma:.5f}")

        np.random.seed(7319014)
        noise = np.random.normal(0, sigma, size=N + 1)

        y_exp = y + noise

        a_appr, _ = np.polyfit(t, np.log(y_exp - a), 1)
        a_appr = [a, a_appr]

        print('МНК-оцінки коефіцієнтів:')
        print(f'a = {a_appr[0]:.5f}, b = {a_appr[1]:.5f}')

        y_appr = get_polinom(a_appr[0], a_appr[1], t)

        d_a = np.abs((a - a_appr[0]) / a)
        d_b = np.abs((b - a_appr[1]) / b)

        print('Відносні похибки коефіцієнтів:')
        print(f'd_a = {d_a:.5f}, d_b = {d_b:.5f}')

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
        plt.plot(t, y_appr, 'g-', linewidth=1.0, label='Ідентифікована модель')
        plt.xlabel('Значення аргументу t')
        plt.ylabel('Значення функцій y(t)')
        plt.legend()
        plt.grid(True)
        plt.title(f'Уровень шума: {noise_level}')
        plt.show()
