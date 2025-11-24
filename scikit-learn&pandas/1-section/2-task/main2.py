import pandas as pd

dataFrame = pd.read_csv('2.csv')
print(dataFrame)

space_count = dataFrame.isnull().sum().sum()
print("Количество пробелов в данных:", space_count)

mean_value = dataFrame.mean()
resultDataFrame = dataFrame.fillna(mean_value)

print("\nNew data frame with correct value:")
print(resultDataFrame)

resultDataFrame.to_csv('2_corrected.csv', index=False)
