import pandas as pd

try:
    data = pd.read_csv('4.csv')
except FileNotFoundError:
    print("Файл не знайдено. Будь ласка, переконайтеся, що файл '4.csv' існує у вказаному місці.")
    exit()

mean_param1 = data['Param1'].mean()
mean_param2 = data['Param2'].mean()

numerator = ((data['Param1'] - mean_param1) * (data['Param2'] - mean_param2)).sum()
denominator = (((data['Param1'] - mean_param1)**2).sum() * ((data['Param2'] - mean_param2)**2).sum())**0.5

correlation = numerator / denominator
print(f"Кореляція між Param1 і Param2: {correlation:.2f}")

min_value = data['Param1'].min()
print(f"Мінімальний елемент у Param1: {min_value}")
