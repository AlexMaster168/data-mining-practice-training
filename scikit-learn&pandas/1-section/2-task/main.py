import pandas as pd
import numpy as np

try:
    data = pd.read_csv('2.csv')
    missing_count = data.select_dtypes(include=[np.number]).isnull().sum()

    if missing_count.sum() > 0:
        print(f"Знайдено {missing_count.sum()} відсутніх значення(ь) у числових рядах.")
        for col in missing_count.index:
            median_value = data[col].median()
            data[col] = data[col].fillna(median_value)
        data.to_csv('2_updated.csv', index=False)

        print("Відсутні значення у числових рядах заповнено медіанним. Оновлений файл збережено як '2_updated.csv'")
    else:
        print("У числових рядах відсутні значення не знайдено.")

except FileNotFoundError:
    print("Файл не знайдено. Будь ласка, переконайтеся, що файл '2.csv' існує у вказаному місці.")
except Exception as e:
    print(f"Сталася помилка: {e}")
