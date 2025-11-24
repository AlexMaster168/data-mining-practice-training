import numpy as np
import matplotlib.pyplot as plt

if __name__ == '__main__':
    print('------------------\nЗавдання 3.1\n------------------')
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
    print(f"Частоти  F0 = {Fnotes[0]:5f}  F1 = {Fnotes[1]:5f}   F2 = {Fnotes[2]:5f}")

    t = np.linspace(0, SECONDS, NS, endpoint=False)
    y = A * (np.cos(2 * np.pi * Fnotes[0] * t) + np.cos(2 * np.pi * Fnotes[1] * t) + np.cos(2 * np.pi * Fnotes[2] * t))

    for koef_noise in range(15, 61, 5):
        noise_level = A * koef_noise
        print(f"\nКоефіцієнт шуму {koef_noise} ;  рівень шуму = {noise_level}")

        np.random.seed(78363 + GN)

        noise = np.random.uniform(-noise_level, noise_level, NS)
        y_noise = y + noise

        sp_yn = np.abs(np.fft.fft(y_noise)) / NS

        plt.figure()
        plt.rc('font', size=9)
        plt.rcParams['font.family'] = 'Times New Roman'

        plt.subplot(2, 1, 1)
        plt.plot(t, y_noise, 'g', linewidth=0.4, label=f'Сигнал + шум (Коеф. шуму: {koef_noise})')
        plt.plot(t, y, 'b', linewidth=1.75, label='Сигнал без шуму')
        plt.ylabel('Амплітуда коливань y(t)')
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(sp_yn[:int(NS / 2)], 'm', linewidth=1.0, label='Амплітудний спектр')
        plt.xlabel('Номер гармоніки k')
        plt.ylabel('Амплітудний спектр S(k)')
        plt.legend()
        plt.grid(True)
        plt.show()
