import pandas as pd

dataFrame = pd.read_csv('4.csv')

first_column = dataFrame.iloc[:, 0]
third_column = dataFrame.iloc[:, 2]

correlation = first_column.corr(third_column)
print("Кореляція між першим і третім рядками:", correlation)

max_element_second_column = dataFrame.iloc[:, 1].max()
print("Максимальний елемент у другому стовпчику:", max_element_second_column)
