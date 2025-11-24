import pandas as pd

try:
    data = pd.read_csv('1.csv')
    duplicate_count = data.duplicated(subset=['Param1', 'Param2']).sum()

    if duplicate_count > 0:
        print(f"Знайдено {duplicate_count} дублікат(ів) у вказаних стовпцях.")
        data.drop_duplicates(subset=['Param1', 'Param2'], inplace=True)
        data.to_csv('1_updated.csv', index=False)
        print("Дублікати видалено, і оновлений файл CSV збережено як '1_updated.csv'")
    else:
        print("У вказаних стовпцях дублікати не знайдено.")

except FileNotFoundError:
    print("Файл не знайдено. Будь ласка, переконайтеся, що файл '1.csv' існує у вказаному місці.")
except Exception as e:
    print(f"Сталася помилка: {e}")
