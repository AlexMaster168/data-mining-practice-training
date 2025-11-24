import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm
from scipy.signal import butter, filtfilt


def butter_lowpass(cutoff, fs, order=5):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = filtfilt(b, a, data)
    return y


if __name__ == '__main__':
    PI2 = 2 * np.pi
    GN = 2
    SN = 16
    noise_levels = [0.0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
    results = []

    df = pd.read_csv('avia_pass_comma.csv')

    col = list([column for column in df])
    columns = len(col)

    COL_NO = 1
    y0 = dm.changing_types(col[COL_NO], df, False)
    N = len(y0)
    t = np.arange(1, N + 1, 1)
    n_year = int(N / 12)

    fs = 1.0
    cutoff = 1.0 / 12

    for noise_level in noise_levels:
        np.random.seed(78363 + GN + SN)

        noise_level_abs = noise_level * np.mean(y0)
        noise = np.random.uniform(-noise_level_abs, noise_level_abs, N)
        y0 = y0 + noise

        cgk0 = dm.deriv_antideriv(y0, t, 2)
        Nc = len(cgk0)
        cgk = np.zeros(N, float)
        cgk[N - Nc:] = cgk0
        tr = y0 - cgk

        tr_filtered = butter_lowpass_filter(tr, cutoff, fs)

        tn = np.zeros(n_year)
        harm_ampl = np.zeros(n_year)
        harm_mean = np.zeros(n_year)
        harm_min = np.zeros(n_year)

        for year in range(n_year):
            tn[year] = 12 * (year + 1)
            harm_ampl[year] = np.max(tr_filtered[(year) * 12:(year + 1) * 12 - 1]) - np.min(
                tr_filtered[(year) * 12:(year + 1) * 12 - 1])
            harm_mean[year] = np.mean(tr_filtered[(year) * 12:(year + 1) * 12 - 1])
            harm_min[year] = np.min(tr_filtered[(year) * 12:(year + 1) * 12 - 1])

        ddy, a_ampl, n_opt, hA_nodes = dm.structure_identification(tn[:11], harm_ampl[:11], 3, part=0.6)
        hA = dm.get_polinom(a_ampl, t)

        ddy, a, n_opt, hA_nodes = dm.structure_identification(tn[:11], harm_mean[:11], 3, part=0.6)
        hA_mean = dm.get_polinom(a, t)

        ddy, a_min, n_opt, hA_nodes = dm.structure_identification(tn[:11], harm_min[:11], 3, part=0.6)
        hA_min = dm.get_polinom(a_min, t)

        My = 12
        cgk_for = np.zeros(N)
        cgk_for[N - My:] = cgk[N - 2 * My:N - My] * hA[N - My:] / hA[N - 2 * My:N - My] + hA_min[N - My:] - hA_min[
                                                                                                            N - 2 * My:N - My]

        forecast = np.zeros(N)
        forecast[N - My:] = tr_filtered[N - My:] + cgk_for[N - My:]

        df_values = y0[N - My:] - forecast[N - My:]
        ddf_max = np.max(df_values)
        ddf_rel_max = ddf_max / np.max(y0)
        ddf_rel_rms = np.sqrt(np.mean(df_values ** 2)) / np.max(y0)
        ddf_max_percent = ddf_rel_max * 100

        results.append((noise_level, ddf_max, ddf_rel_max, ddf_rel_rms, ddf_max_percent))

        plt.figure(figsize=(12, 8))

        plt.subplot(3, 1, 1)
        plt.plot(t[:N - 12], y0[:N - 12], 'b-', linewidth=1.25, label='Вхідний процес y(t) - інтервал аналізу 11 років')
        plt.plot(t[N - 12:], y0[N - 12:], 'm-', linewidth=1.25, label='Вхідний процес y(t) - інтервал прогнозу 1 рік')
        plt.plot(t, tr_filtered, 'g--', linewidth=1.5, label='Оцінка і прогноз тренду g*(t)')
        plt.title(f"рівень шумів {noise_level}")
        plt.legend()
        plt.grid(True)

        plt.subplot(3, 1, 2)
        plt.plot(t[N - 2 * My:N - My + 1], cgk[N - 2 * My:N - My + 1], 'b-', linewidth=1.0, label='КГК за 11-й рік')
        plt.plot(t[N - My:], cgk_for[N - My:], 'r-', linewidth=1.75, label='Прогноз КГК на 12-й рік')
        plt.legend()
        plt.grid(True)

        plt.subplot(3, 1, 3)
        plt.plot(t[N - 4 * My:], y0[N - 4 * My:], 'b-', linewidth=1.0, label='вхідний процес за останні 4 роки')
        plt.plot(t[N - My:], forecast[N - My:], 'r-', linewidth=1.75, label='прогноз на 12-й рік')
        plt.plot(t[N - 4 * My:], tr_filtered[N - 4 * My:], 'g--', linewidth=1.5, label='Оцінка і прогноз тренду g*(t)')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    df_results = pd.DataFrame(results, columns=["noise_level", "Максимальне абсолютне відхилення, тис.",
                                                "Максимальне відносне відхилення",
                                                "Відносне відхилення СКВ, %",
                                                "Максимальне відхилення у процентах"])
    df_results.to_csv('results_table.csv', index=False)
    print(df_results)
