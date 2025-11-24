import numpy as np
import matplotlib.pyplot as plt


def derivative(g, t, n):
    T = np.max(t) - np.min(t)
    if n == 0:
        return g
    else:
        N1 = len(g) - 1
        y = np.zeros(N1, float)
        for k in range(N1):
            y[k] = g[k + 1] - g[k]
        y = y * N1 / T
        return derivative(y, t, n - 1)


def antiderivative(g, t, n):
    T = np.max(t) - np.min(t)
    N = len(g)
    if n == 0:
        return g
    else:
        y = np.zeros(N, float)
        y[0] = 0
        for k in range(1, N):
            y[k] = y[k - 1] + g[k]
        y = y * T / N
        y = y - np.mean(y)
        return antiderivative(y, t, n - 1)


def deriv_antideriv(g, t, n):
    y = derivative(g, t, n)
    y = antiderivative(y, t, n)
    return y


if __name__ == '__main__':
    print('-------------------------------\nПрограма комплексного застосування')
    print('алгоритмів фільтрації та декомпозиції\n-------------------------------')
    PI2 = np.pi
    SAMPLES_PER_SECOND = 4000
    SECONDS = 1
    NS = int(SAMPLES_PER_SECOND * SECONDS)
    GN = 2
    SN = 16

    noise_levels = [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]

    for noise_level in noise_levels:
        print(f"Час спостережень {SECONDS} с; кількість відліків {SAMPLES_PER_SECOND}; noise_level = {noise_level}")
        t = np.linspace(0, SECONDS, NS)
        N = len(t)
        f_ind = np.linspace(0, NS, NS)
        f = f_ind / SECONDS
        dt = t[1] - t[0]
        df = f[1] - f[0]

        An = [1, 20, 10, 5]
        An[0] = An[0] + GN * 0.1
        An[1] = An[1] - 0.05 * SN
        An[2] = An[2] + 0.01 * SN
        An[3] = An[3] + 0.002 * SN
        M = len(An)

        g = np.zeros(N) + An[0]
        for m in range(1, M):
            g = g + An[m] * t ** m

        Fn = np.array([10.0, 17.0, 24.0])
        Fn = Fn * (1 + 0.01 * SN)
        M = len(Fn)
        p = np.zeros(N)
        F = Fn / SECONDS

        for m in range(M):
            p += np.sin(PI2 * F[m] * t)

        y0 = g + p
        np.random.seed(78363 + GN)
        noise = np.random.uniform(-noise_level, noise_level, N)

        y = y0 + noise

        t2 = np.linspace(0, 2 * SECONDS, 2 * NS)
        f2 = np.linspace(0, 2 * NS, 2 * NS)
        N2 = len(t2)

        y_rev = y[::-1]
        y2 = np.zeros(N2)
        y2[:N] = y
        y2[N:N2] = y_rev

        spy = np.fft.rfft(y2) / N
        s_demo = spy
        NN = len(spy)
        s_re = s_demo.real
        s_im = s_demo.imag

        Flff = 50
        Mlff = int(Flff / df)
        spy = np.fft.rfft(y2) / N
        s_demo = spy
        NN = len(spy)
        s_re = s_demo.real
        s_im = s_demo.imag

        Flff = 50
        Mlff = int(Flff / df)
        spy[Mlff:N2 - Mlff] = 0

        yF = np.fft.irfft(spy) * N

        yF1 = yF[:N]
        dy = np.amax(y0 - yF1)
        ym = np.amax(y0)
        ddy = dy / ym
        s_re_max = np.amax(s_re)
        s_im_max = np.amax(s_im)
        print(f"Відносне відхилення оцінки всієї моделі y(t): {ddy:0.5f} ({ddy * 100:0.2f}%)")
        print(f"максимум дійсної частини {s_re_max:0.5f}; максимум уявної частини {s_im_max:0.5f}")
        print(f"співвідношення уявної частини до дійсної {s_im_max / s_re_max:0.5f}")

        cgk = deriv_antideriv(yF1, t, 2)
        N1 = len(cgk)
        tr = yF1[:N1] - cgk

        dp = cgk - p[:N1]
        ddp = np.amax(dp) / np.amax(y0)
        dtr = tr - g[:N1]
        ddtr = np.amax(dtr) / np.amax(y0)
        print(f"Відносне відхилення КГК: {ddp:0.5f} ({ddp * 100:0.2f}%) "
              f"Відносне відхилення тренду: {ddtr:0.5f} ({ddtr * 100:0.2f}%)")

        nt1 = int(0.25 * N)
        nf1 = 2
        nf2 = 60

        GR_Variant = 1

        plt.figure()
        plt.rc('font', size=9)
        plt.rcParams['font.family'] = 'Times New Roman'
        if GR_Variant == 1:
            plt.subplot(3, 1, 1)
            plt.plot(t2[:nt1], y2[:nt1], 'g-', linewidth=0.5,
                     label='y(t) = y0(t) + ξ(t), noise_level =' + str(noise_level))
            plt.plot(t[:nt1], y0[:nt1], 'b-', linewidth=1.75, label='модель без шуму y0(t)')
            plt.grid(True)
            plt.legend()
            plt.title('Графік сигналу з різним рівнем шуму')
            plt.xlabel('Час, с')
            plt.ylabel('Амплітуда')

            plt.subplot(3, 1, 2)
            plt.plot(f_ind[:NN - 3], s_re[:-3], 'b-', linewidth=1.0, label='дійна частина')
            plt.plot(f_ind[:NN - 3], s_im[:-3], 'r--', linewidth=1.0, label='уявна частина')
            plt.xlim(0, 50)
            plt.grid(True)
            plt.legend()
            plt.title('Амплітудний спектр сигналу')
            plt.xlabel('Частота, Гц')
            plt.ylabel('Амплітуда')
            plt.text(30, 0.5, f'noise_level = {noise_level}', fontsize=8, verticalalignment='bottom')

            plt.subplot(3, 1, 3)
            plt.plot(t2[:len(f_ind)], y0[:len(f_ind)], 'g--', linewidth=1.25,
                     label='ідеальна модель без шуму y0(t)=g(t)+p(t)')
            plt.plot(t2[:len(f_ind)], yF1[:len(f_ind)], 'r-', linewidth=1.0, label='оцінка всієї моделі yF(t)')
            plt.grid(True)
            plt.legend()
            plt.title('Порівняння ідеальної моделі та оцінки')
            plt.xlabel('Час, с')
            plt.ylabel('Амплітуда')

        else:
            plt.subplot(3, 1, 1)
            plt.plot(t2[:len(f_ind)], y0[:len(f_ind)], 'g--', linewidth=1.25,
                     label='ідеальна модель без шуму y0(t)=g(t)+p(t), noise_level =' + str(noise_level))
            plt.plot(t2[:len(f_ind)], yF1[:len(f_ind)], 'b-', linewidth=1.5,
                     label='оцінка моделі з шумом y0*(t)=g*(t)+p*(t)')
            plt.grid(True)
            plt.legend()
            plt.title('Графік ідеальної моделі та оцінки моделі з шумом')
            plt.xlabel('Час, с')
            plt.ylabel('Амплітуда')

            plt.subplot(3, 1, 2)
            plt.plot(t[:N1], p[:N1], 'g--', linewidth=1.25, label='ідеальна модель КГК р(t)')
            plt.plot(t[:N1], cgk[:N1], 'b-', linewidth=1.5, label='оцінка моделі КГК p*(t)')
            plt.grid(True)
            plt.legend()
            plt.title('Графік ідеальної моделі КГК та оцінки')
            plt.xlabel('Час, с')
            plt.ylabel('Амплітуда')

            plt.subplot(3, 1, 3)
            plt.plot(t[:N1], g[:N1], 'g--', linewidth=1.25, label='ідеальна модель тренду g(t)')
            plt.plot(t[:N1], tr[:N1], 'b-', linewidth=1.5, label='оцінка моделі тренду tr(t)')
            plt.grid(True)
            plt.legend()
            plt.title('Графік ідеальної моделі тренду та оцінки')
            plt.xlabel('Час, с')
            plt.ylabel('Амплітуда')

        plt.tight_layout()
        plt.show()



