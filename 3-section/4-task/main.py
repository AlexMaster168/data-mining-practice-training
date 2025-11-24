import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter, ellip


def butter_lowpass(cutoff, fs, order=5):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def butter_bandstop(lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = ellip(order, 1, 40, [low, high], btype='bandstop', analog=False)
    return b, a


def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y


def butter_bandstop_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandstop(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y


if __name__ == '__main__':
    print('------------------\nЗавдання 3.4\n------------------')
    SAMPLES_PER_SECOND = 40000
    SECONDS = 1
    NS = int(SAMPLES_PER_SECOND * SECONDS)

    GN = 2
    SN = 16

    Fnotes = np.array([260.0, 330.0, 392.0])
    A = 20 - GN
    Fnotes[0] = Fnotes[0] + (10 + SN) * 0.15
    Fnotes[1] = Fnotes[1] + (15 + SN) * 0.1
    Fnotes[2] = Fnotes[2] + (35 - SN) * 0.2
    print('Розрахунок параметрів завдання:')
    print(f"Амплітуда А = {A:5f}")
    print(f"Частоти  F0 = {Fnotes[0]}  F1 = {Fnotes[1]}   F2 = {Fnotes[2]}")

    t = np.linspace(0, SECONDS, NS, endpoint=False)
    y = A * (np.cos(2 * np.pi * Fnotes[0] * t) + np.cos(2 * np.pi * Fnotes[1] * t) + np.cos(2 * np.pi * Fnotes[2] * t))

    koef_noise = 5
    noise_level = A * koef_noise
    print(f"\nКоефіцієнт шуму {koef_noise} ;  рівень шуму = {noise_level}")

    np.random.seed(78363 + GN)
    noise = np.random.uniform(-noise_level, noise_level, NS)
    y_noise = y + noise

    delta_freqs = np.arange(0.05, 0.51, 0.05)
    cutoff_freqs = [395.8 * (1 + delta) for delta in delta_freqs]

    deviations = []
    relative_errors = []

    for delta, cutoff in zip(delta_freqs, cutoff_freqs):
        y_lowpass_filtered = butter_lowpass_filter(y_noise, cutoff, SAMPLES_PER_SECOND)

        lowcut = Fnotes[0]
        highcut = Fnotes[1]
        y_bandstop_filtered = butter_bandstop_filter(y_lowpass_filtered, lowcut, highcut, SAMPLES_PER_SECOND)

        deviation = np.mean(np.abs(y_bandstop_filtered - y))
        deviations.append(deviation)

        relative_error = (deviation / np.mean(np.abs(y))) * 100
        relative_errors.append(relative_error)

        print(
            f"∆f = {delta}   F_LF = {cutoff:5f}   СКВ похибки оцінки = {deviation:5f}   Значення відносної похибки = {relative_error:5f}")

        plt.figure()
        plt.rc('font', size=9)
        plt.rcParams['font.family'] = 'Times New Roman'

        plt.subplot(2, 1, 1)
        plt.plot(t, y_noise, 'g', linewidth=0.4, label='Сигнал + шум')
        plt.plot(t, y_bandstop_filtered, 'r', linewidth=1.5, label=f'Режекторний фільтр (F0-F1)')
        plt.ylabel('Амплітуда коливань y(t)')
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(deviations, 'b', linewidth=1.0, label='СКВ похибки оцінки')
        plt.xlabel('Індекс зрізу')
        plt.ylabel('СКВ похибки оцінки')
        plt.legend()
        plt.grid(True)
        plt.show()

    optimal_idx = np.argmin(deviations)
    optimal_delta = delta_freqs[optimal_idx]
    optimal_cutoff = cutoff_freqs[optimal_idx]
    optimal_deviation = deviations[optimal_idx]
    optimal_relative_error = relative_errors[optimal_idx]

    print(f"\nОптимальне значення:")
    print(
        f"∆f* = {optimal_delta}   F_LF* = {optimal_cutoff:5f}   СКВ похибки оцінки* = {optimal_deviation:5f}   Значення відносної похибки* = {optimal_relative_error:5f}")

    optimal_lowpass_filtered = butter_lowpass_filter(y_noise, optimal_cutoff, SAMPLES_PER_SECOND)
    optimal_bandstop_filtered = butter_bandstop_filter(optimal_lowpass_filtered, Fnotes[0], Fnotes[1],
                                                       SAMPLES_PER_SECOND)

    plt.figure()
    plt.rc('font', size=9)
    plt.rcParams['font.family'] = 'Times New Roman'

    plt.subplot(2, 1, 1)
    plt.plot(t, y_noise, 'g', linewidth=0.4, label='Сигнал + шум')
    plt.plot(t, optimal_bandstop_filtered, 'b', linewidth=1.5, label=f'Оптимальний режекторний фільтр')
    plt.ylabel('Амплітуда коливань y(t)')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(t, y, 'r', linewidth=1.5, label='Ідеальний сигнал')
    plt.plot(t, optimal_bandstop_filtered, 'b', linewidth=1.5, label=f'Оптимальний режекторний фільтр')
    plt.xlabel('Час, с')
    plt.ylabel('Амплітуда коливань y(t)')
    plt.legend()
    plt.grid(True)
    plt.show()
