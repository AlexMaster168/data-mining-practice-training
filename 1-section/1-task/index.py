import numpy as np
import matplotlib.pyplot as plt


def get_polinom(a, t):
    return np.polyval(a[::-1], t)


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
        a_appr = np.polyfit(t, y_exp, len(a) - 1)[::-1]
        print('МНК-оцінки коефіцієнтів:')
        print(', '.join(['{:.5f}'.format(i) for i in a_appr]))
        p = np.poly1d(a_appr[::-1])
        print('Оцінка полінома матиме вигляд:')
        print(p)
        print('Отримані коефіцієнти у порядку, де індекс коефіцієнта дорівнює ступеню аргумента')
        print(', '.join(['{:.5f}'.format(i) for i in a_appr]))
        d_a = np.abs((a - a_appr) / a)
        print('Відносні похибки коефіцієнтів')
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
        plt.plot(t, y_appr, 'g-', linewidth=1.0, label='Ідентифікована модель')
        plt.xlabel('Значення аргументу t')
        plt.ylabel('Значення функцій y(t)')
        plt.legend()
        plt.grid(True)
        plt.title(f'Уровень шума: {noise_level}')
        plt.show()
