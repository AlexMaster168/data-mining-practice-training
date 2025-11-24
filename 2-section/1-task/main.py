import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def get_polinom(a, t):
    N = len(t)
    M = len(a)
    y = np.zeros(N)
    for i in range(N):
        y[i] = a[0]
    if M == 0:
        return y
    for i in range(N):
        t_pow = 1
        for k in range(1, M):
            t_pow *= t[i]
            y[i] += a[k] * t_pow
    return y


def least_squares(t, y_exp, M):
    N = len(t)
    A = np.vander(t, M + 1, increasing=True)
    a = np.linalg.lstsq(A, y_exp, rcond=None)[0]
    return a


def get_polinom_coef(y_exp, t, M):
    a_c = least_squares(t, y_exp, M)
    return a_c


if __name__ == '__main__':
    GN = 2
    SN = 16

    N_year = 365
    N_pr = int(0.6 * N_year)
    N_month = 30
    N_all = N_year + N_month
    t = np.linspace(0, N_year / N_all, N_all)
    t_train = t[:N_year]
    t_test = t[N_year:]

    a = np.zeros(4)
    a[0] = 10 + 0.05 * SN
    a[1] = 1 + 0.1 * SN
    a[2] = 0.2 + 0.01 * GN
    a[3] = 0.5

    results = []

    print('Коефіцієнти моделі без шумів:')
    print(a)

    y = get_polinom(a, t)

    noise_levels = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    for idx, noise_level in enumerate(noise_levels, 1):
        sigma = noise_level
        print(f"\n--- Шумовий рівень: {noise_level} ---")
        print(f"СКВ для моделі шуму: {sigma:5f}")

        np.random.seed(7319014)
        noise = np.random.normal(0, sigma, size=N_all)
        y_exp = y + noise

        M = 3
        a_c = get_polinom_coef(y_exp, t, M)
        print(f"Коефіцієнти поліноміальної апроксимації за МНК:")
        print(a_c)

        y_pred_train = get_polinom(a_c, t_train)
        y_pred_test = get_polinom(a_c, t_test)

        sq_error = np.sqrt(np.mean((y_pred_test - (y_exp[N_year:])) ** 2))
        results.append([idx, noise_level, M, sq_error])

        plt.figure(figsize=(10, 6))
        plt.plot(t, y, label='Ідеальна модель', color='b')
        plt.scatter(t, y_exp, c='r', label='Експериментальні дані', alpha=0.5)
        plt.plot(t_train, y_pred_train, c='g', label='Поліноміальна апроксимація (пробна вибірка)', linestyle='--')
        plt.plot(t_test, y_pred_test, c='m', label='Поліноміальна апроксимація (контрольна вибірка)', linestyle='-.')
        plt.title(f'Шумовий рівень: {noise_level}')
        plt.xlabel('t')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True)
        plt.show()

    df = pd.DataFrame(results,
                      columns=['Номер дослідження', 'Рівень шуму', 'Оптимальна структура моделі (ступень поліному)',
                               'Похибка прогнозу (СКВ відхилення)'])
    df['Похибка прогнозу (СКВ відхилення)'] = df['Похибка прогнозу (СКВ відхилення)'].map('{:.5f}'.format)
    print(df)

    df.to_csv('text.txt', index=False, sep='\t', float_format='%g')
