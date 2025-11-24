import pandas as pd

dataFrame = pd.read_csv('5.csv')

profitByMake = dataFrame.groupby('Make')['Income'].sum()
maxProfitMake = profitByMake.idxmax()
print("Автомобілі марки {}, принесли найбільший прибуток.".format(maxProfitMake))

profitByShop = dataFrame.groupby('Shop')['Income'].sum()
maxProfitShop = profitByShop.idxmax()
print("Форма торгівлі {}, є найбільш прибутковою.".format(maxProfitShop))
