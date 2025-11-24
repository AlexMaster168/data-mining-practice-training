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
        return y[0]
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

def generate_models(start, end, num_bits):
    models = {}
    for i in range(start, end + 1):
        binary = [(i >> j) & 1 for j in range(num_bits - 1, -1, -1)]
        models[i] = binary
    return models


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

    a_true = np.zeros(4)
    a_true[0] = 10 + 0.05 * SN
    a_true[1] = 0
    a_true[2] = 0
    a_true[3] = 0.5

    print('Справжній коефіцієнт моделі:')
    print(a_true)

    y_true = get_polinom(a_true, t)

    noise_levels = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    results = []
    models = generate_models(0, 15, 4)

    # models = {
    #     'None': (0, 0, 0, 0),
    #     '1': (0, 0, 0, 1),
    #     '2': (0, 0, 1, 0),
    #     '3': (0, 0, 1, 1),
    #     '4': (0, 1, 0, 0),
    #     '5': (0, 1, 0, 1),
    #     '6': (0, 1, 1, 0),
    #     '7': (0, 1, 1, 1),
    #     '8': (1, 0, 0, 0),
    #     '9': (1, 0, 0, 1),
    #     '10': (1, 0, 1, 0),
    #     '11': (1, 0, 1, 1),
    #     '12': (1, 1, 0, 0),
    #     '13': (1, 1, 0, 1),
    #     '14': (1, 1, 1, 0),
    #     '15': (1, 1, 1, 1),
    # }

    for idx, noise_level in enumerate(noise_levels, 1):
        sigma = noise_level
        print(f"\n--- Шумовий рівень: {noise_level} ---")

        np.random.seed(7319014)
        noise = np.random.normal(0, sigma, size=N_all)
        y_exp = y_true + noise

        sq_errors = []

        for model_num, params in models.items():
            M = sum(params)
            a_c = get_polinom_coef(y_exp, t, M)
            y_pred = get_polinom(a_c, t)

            mid_point = int(N_year / 2)
            B = np.array([
                y_exp[mid_point - 1],
                y_exp[mid_point],
                y_exp[mid_point + 1]
            ])

            A = np.vander([t[mid_point - 1], t[mid_point], t[mid_point + 1]], M + 1, increasing=True)

            if A.shape[0] == A.shape[1]:
                a_sol = np.linalg.solve(A, B)
                y_pred_mid = get_polinom(a_sol, [t[mid_point]])  # Исправленная строка
            else:
                a_sol = np.zeros(M + 1)
                y_pred_mid = 0

            sq_error = np.sqrt(np.mean((y_pred - y_exp) ** 2))
            sq_errors.append(sq_error)

            if model_num == '9':
                print(f"Справжня модель (МНК): {a_c}")
                print(f"Справжня модель (система рівнянь): {a_sol}")
                print(f"Похибка прогнозу для моделі {model_num}: {sq_error:.5f}")

            if noise_level == 0.001 and model_num in ['9', 'None', '3']:
                plt.figure(figsize=(12, 6))
                plt.plot(t, y_true, label='Справжній сигнал', color='blue')
                plt.scatter(t, y_exp, c='r', label='Експериментальні дані', alpha=0.5)
                plt.plot(t, y_pred, c='g', label=f'Поліноміальна апроксимація моделі {model_num}', linestyle='--')
                plt.plot(t[mid_point], y_pred_mid, 'ko', label=f'Прогноз в точці t={t[mid_point]}')
                plt.title(f'Шумовий рівень: {noise_level}, Модель {model_num}')
                plt.xlabel('t')
                plt.ylabel('y')
                plt.legend()
                plt.grid(True)
                plt.show()

            results.append([idx, noise_level] + sq_errors)

    columns = ['Номер дослідження', 'Рівень шуму'] + [f'Похибка для моделі {i}' for i in models.keys()]
    df = pd.DataFrame(results, columns=columns)
    df['Похибка для моделі 9'] = df['Похибка для моделі 9'].map('{:.5f}'.format)
    print(df)
    df.to_csv('results.csv', index=False)
