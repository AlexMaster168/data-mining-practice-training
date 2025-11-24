# -----------------------------------------------------------------
#Бібліотека функцій для вирішення задач Data Minig
#------------------------------------------------------------------

import numpy as np
import pandas as pd
from scipy import signal

# функція розрахунку значень експоненційної моделі
# a, b - параметри експоненційної моделі;
# t - масив значень аргументу
# y - масив значень поліноміальної функції

def exp_model(a, b, t):
    N = len(t)
    y = np.zeros(N, float)
    y = a + np.exp(b * t)
    return y

# функція швидкого обчислення значень ступеневого поліному
# a - список, кортеж або масив відомих параметрів ідеальної моделі;
# t - масив значень аргументу
# y - масив значень поліноміальної функції

def get_polinom(a, t):
    N = len(t)
    M = len(a)
    # визначення структури масиву numpy
    y = np.zeros(N,float)
    for i in range(N):
        y[i] = a[0]
    if M==0:
        return y
    for i in range(N):
        t_pow = 1
        for k in range(1,M):
            t_pow *= t[i]
            y[i] += a[k] * t_pow
    return y 

# Функція для отримання числових масивів із CSV файлів з сеператором "," (кома)
# column_name - найменування стовбця (string); data - об'єкт типу Data Frame
# if_need_reverse = True (по замовчанню), якщо потрібно розгорнути
#стовбець у зворотному порядку; 
#треба встановити if_need_reverse = False якщо дана операція не потрібна
def changing_types(column_name, data, if_need_reverse = True):
    s = list(data[column_name])
    N = len(s)
    y = np.zeros(N)
    if if_need_reverse:
        s.reverse()
    try:
        for i in range(N):
            y[i] = float(s[i])
        return y      
    except:    
        if s[0].count('-') >= 1:
            return s
   
        elif "$" in s[0]:
            for i in range(N):
                s[i]=s[i].replace('$','')
            k = s[0].count(',')
            if k==1:
                for i in range(N):
                    s[i] = s[i].replace(',', '.')
                    y[i] = float(s[i])
            elif k > 1:
                for i in range(N):
                    s[i] = s[i].replace(',', '',k)
                    y[i] = float(s[i])
        return y
    
# Функція чисельного диференціювання
# y - масив значень функції
# t - масив значень аргументу функції
# n - порядок похідної
# Увага! Кожне диференціювання зменшує вихідний масив на 1 елемент
# порівняно із вхідним
def derivative(g, t, n):
    T = np.max(t) - np.min(t)
    if n == 0:
        return g
    else:
        N1 = len(g)-1
        y = np.zeros(N1,float)
        for k in range(N1):
            y[k] = g[k+1]-g[k]
        y = y * N1 / T
        return derivative(y, t, n-1)

# Функція чисельного інтегрування
# y - масив значень функції
# t - масив значень аргументу функції
# n - порядок інтегралу
def antiderivative(g, t, n):
    T = np.max(t) - np.min(t)
    N = len(g)  
    if n == 0:
        return g
    else:
        y = np.zeros(N,float)
        y[0] = g[0]
        for k in range(1,N):
            y[k] = y[k-1] + g[k]
        y = y * T / N
        y = y - np.mean(y) # зменшуємо на середнє значення
        return antiderivative(y, t, n-1)

# Функція чисельного диференціювання - інтегрування
# спочатку вхідна функція n разів диференцюється,
# а потім n разів інтегрується
    
def deriv_antideriv(g, t, n):
    y = derivative(g, t, n)
    y = antiderivative(y, t, n)
    return y

# t_nodes, y_nodes - координати вузлів інтерполяції
# t - масив значень аргументу для визначення значень
# інтерполяційного поліному y
# як правило, len(t) >> len(t_nodes)
# n - задана ступень інтерполіційного поліному

def nodes_interpolatson(t_nodes, y_nodes, t, n):
    N = len(t_nodes)
    if N != len(y_nodes):
        print('ПОМИЛКА! Невідповідність довжини масивів аргументу і функції')
    else:
        a = np.polyfit(t_nodes,y_nodes, n)
        a = a[::-1]
        y = get_polinom(a, t)
    return a, y

# функція структурної ідентифікації на класі поліномів на вище n-го стурпеню
# вхідні параметри:
#  t - масив значень аргументу (типу або )
#  y - масив значень функції (типу або )
# part - частина повної вибірки, по якій визначаються параметри моделей
#    0 < part < 1; по замовчанню part = 0.6
# вихідні параметри ddy, a, n_opt, y_opt :
# ddy - відносне відхилення найкращої моделі від масиву y
#  a  - коефіцієнти поліному найкращої моделі
# n_opt - оптимальна ступень поліному
# y_opt - масив значень оптимальної моделі тієї ж розмірності,
# що й масиви t та y

def structure_identification(t, y, n, part = 0.6):
    N = len(t)
    if N != len(y):
        print('ПОМИЛКА! Невідповідність довжини масивів аргументу і функції')
    else:
        N1 = int(N * part)
        N2 = N-N1
        # розділення вибірки на пробну та контрольну
        t1 = t[:N1]
        t2 = t[N1+1:]
        y1 = y[:N1]
        y2 = y[N1+1:]
        n_opt = 3
        ddy_opt = 1e+30
        for k in range(n+1):
            a = np.polyfit(t1, y1, k)
            a = a[::-1]
            y2_appr = get_polinom(a,t2)
            #print('---------------' + str(len(y2_appr)) + '  ,  ' + str(t2))
            ddy = np.var(y2 - y2_appr)
            if ddy < ddy_opt:
                ddy_opt = ddy
                n_opt = k
        a = np.polyfit(t, y, n_opt)
        a = a[::-1]
        y_opt = get_polinom(a, t)
        ddy = np.var(y - y_opt)**0.5
        return ddy, a, n_opt, y_opt

# функція Гевісайда - одинична сходинка при х = х0
# х - масив значень аргументу; х0 - абсциса сходинки
def Heaviside(x, x0):
    n = len(x)
    f = np.zeros(n)
    d_arr = np.abs(x - x0)
    ind = d_arr.argmin()
    f[ind:] += 1
    return f

# empirical distribution function - edf
# емпірична функція розподілу (ЕФР)
# вхід: x - масив значень аргументу для побудови графіку
# z - вибірка випадкових значень  
# як правило len(x) >> len(z)
# вихід: значення ЕФР f, len(f) = len(x)
def edf(x, z):
    n = len(z)
    f = np.zeros(len(x)) 
    for k in range(n):
        f += Heaviside(x, z[k])
    f = f/n
    return f

# Функція обчислення коефіцієету кореляції Пірсона
# для масивів однакової довжини
def corr_coeff(x,y):
    N = len(x)
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    D_x = np.var(x)
    D_y = np.var(y)
    v = (D_x * D_y)**0.5
    v = 1 / v
    Cov = np.sum(x * y)/N - x_mean * y_mean
    return Cov * v

# Функція обчислення нормованої кореляційної функції
# за допомогою кругової дискретної згортки
# для масивів однакової довжини
def circular_roll(y,x):
    N = len(x)
    roll = np.zeros(N)
    Dx = np.var(x);  Dy = np.var(y);  
    v = 1 / (Dx*Dy)**0.5
    Mx = np.mean(x); My = np.mean(y)
    Mxy = Mx * My
    f = np.zeros(N)
    f = y
    for k in range(N):
        roll[k] = np.sum(x*f)
        y0 = f[N-1]
        for n in range(1,N):
            f[N-n] = f[N-n-1]
        f[0] = y0
    return ((roll / N) - Mxy) * v


# Функція обчислення нормованої кореляційної функції
# за допомогою швидкого пертворення Фур'є
# для масивів однакової довжини
def furie_roll(x,y):
    N = len(x)
    roll = np.zeros(N)
    Dx = np.var(x);  Dy = np.var(y);  
    v = 1 / (Dx*Dy)**0.5
    Mx = np.mean(x); My = np.mean(y)
    Mxy = Mx * My
    Fx = np.fft.rfft(x)
    Fy = np.fft.rfft(y)
    Fxy = Fx * Fy
    roll = np.fft.irfft(Fxy).real
    return ((roll / N) - Mxy) * v

# Функція обчислення нормованої кореляційної функції
# за допомогою швидкого пертворення Фур'є
# та функції correlate() модуля signal бібліотеки SciPy
def furie_roll_scipy(x,y):
    N = len(x)
    roll = np.zeros(N)
    Dx = np.var(x);  Dy = np.var(y);  
    v = 1 / (Dx*Dy)**0.5
    Mx = np.mean(x); My = np.mean(y)
    Mxy = Mx * My
    roll = signal.correlate(x,y,mode='same',method='fft')
    return 0.5 * ((roll / N ) - Mxy) * v



