import pandas as pd

dataFrame = pd.read_csv('1.csv')
print(dataFrame)

duplicate_count = dataFrame.duplicated().sum()

dataFrameWithoutDuplicate = dataFrame.drop_duplicates(keep=False)
dataFrameWithoutDuplicate.reset_index(drop=True, inplace=True)

print("Duplicate count: ", duplicate_count)
print("New data frame without duplicate rows:")
print(dataFrameWithoutDuplicate)

dataFrameWithoutDuplicate.to_csv('1_without_duplicates.csv', index=False)
