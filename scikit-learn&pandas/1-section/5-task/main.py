import pandas as pd

try:
    data = pd.read_csv('5.csv')
except FileNotFoundError:
    print("Файл не знайдено. Будь ласка, переконайтеся, що файл '5.csv' існує у вказаному місці.")
    exit()

brand_profit = data[data['Type'] == 'bike'].groupby('Make')['Income'].sum().idxmax()
print(f"Мотоцикли марки {brand_profit} принесли найбільший прибуток.")

trade_type_profit = data.groupby('Shop')['Income'].sum().idxmin()
print(f"Форма торгівлі {trade_type_profit} є найменш прибутковою.")
