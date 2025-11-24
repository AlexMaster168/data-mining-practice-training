import numpy as np
import matplotlib.pyplot as plt

def generate_Y(X, R_star):
    Y = np.copy(X)
    alpha = 1 - R_star
    K = int(alpha * len(X))
    Z = np.random.uniform(-SN + GN, SN + GN, K)
    Y[:K] = Z
    return Y

def corr_coeff(x, y):
    N = len(x)
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    D_x = np.var(x)
    D_y = np.var(y)
    v = (D_x * D_y)**0.5
    v = 1 / v
    Cov = np.sum(x * y)/N - x_mean * y_mean
    return Cov * v

GN = 2
SN = 16
X = np.random.uniform(-SN + GN, SN + GN, 100)

alpha_values = np.arange(0, 1.01, 0.01)

correlation_coeffs = []

for alpha in alpha_values:
    Y = generate_Y(X, alpha)
    R = corr_coeff(X, Y)
    correlation_coeffs.append(R)

plt.figure(figsize=(10, 5))
plt.plot(alpha_values, correlation_coeffs, '-o', color='b', markersize=4)
plt.title('Залежність коефіцієнта кореляції від параметру α')
plt.xlabel('α')
plt.ylabel('R(X,Y)')
plt.grid(True)
plt.show()

X_large = np.random.uniform(-SN + GN, SN + GN, 100000)
alpha_values_large = np.arange(0, 1.01, 0.01)
correlation_coeffs_large = []

for alpha in alpha_values_large:
    Y_large = generate_Y(X_large, alpha)
    R_large = corr_coeff(X_large, Y_large)
    correlation_coeffs_large.append(R_large)

plt.figure(figsize=(10, 5))
plt.plot(alpha_values_large, correlation_coeffs_large, '-o', color='r', markersize=4)
plt.title('Залежність коефіцієнта кореляції від параметру α (N=100000)')
plt.xlabel('α')
plt.ylabel('R(X,Y)')
plt.grid(True)
plt.show()
