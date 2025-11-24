import pandas as pd
import matplotlib.pyplot as plt

def plot_data(df, col_name, title):
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df[col_name], marker='o', linestyle='-')
    plt.title(title)
    plt.xlabel('Індекс')
    plt.ylabel('Значення')
    plt.grid(True)
    plt.show()

def interpolate_data(df, col_name, method='linear', order=None):
    df[col_name] = df[col_name].interpolate(method=method, order=order)
    return df

try:
    dataFrame = pd.read_csv('3_Even_Парний.csv')
    print(dataFrame)

    print("Перевірка монотоності до інтерполяції Param1:", dataFrame['Param1'].is_monotonic_increasing)
    plot_data(dataFrame, 'Param1', 'Графік першого ряду')

    dataFrame = interpolate_data(dataFrame, 'Param1')
    print(dataFrame)
    print("Перевірка монотоності після інтерполяції Param1:", dataFrame['Param1'].is_monotonic_increasing)
    plot_data(dataFrame, 'Param1', 'Інтерпольований графік першого ряду')

    print("Перевірка монотоності до інтерполяції Param2:", dataFrame['Param2'].is_monotonic_increasing)
    plot_data(dataFrame, 'Param2', 'Графік другого ряду')

    dataFrame = interpolate_data(dataFrame, 'Param2', method='polynomial', order=2)
    print(dataFrame)
    print("Перевірка монотоності після інтерполяції Param2:", dataFrame['Param2'].is_monotonic_increasing)
    plot_data(dataFrame, 'Param2', 'Інтерпольований графік другого ряду')

except FileNotFoundError:
    print("Файл не знайдено. Будь ласка, переконайтеся, що файл '3_Odd_Непарний.csv' існує у вказаному місці.")
except Exception as e:
    print(f"Сталася помилка: {e}")
