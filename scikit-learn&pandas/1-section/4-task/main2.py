import pandas as pd

try:
    data = pd.read_csv('4.csv')
except FileNotFoundError:
    print("Файл не знайдено. Будь ласка, переконайтеся, що файл '4.csv' існує у вказаному місці.")
    exit()

correlation = data['Param1'].corr(data['Param2'])
print(f"Кореляція між Param1 і Param2: {correlation:.2f}")

min_value = data['Param1'].min()
print(f"Мінімальний елемент у Param1: {min_value}")
