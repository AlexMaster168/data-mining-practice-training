import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

if not os.path.exists('images'):
    os.makedirs('images')

if __name__ == '__main__':
    dir_crypto_coins = 'datasets\\crypto_coins\\'
    currency_files = ['0_bitcoin.csv',
                      '1_ethereum.csv',
                      '2_tether.csv',
                      '3_bnb_usd.csv',
                      '4_solana.csv',
                      '5_lido_staked.csv',
                      '6_xrp.csv',
                      '7_usdc.csv',
                      '8_dodecoin.csv',
                      '9_cardano.csv']

    data_frames = []

    for file in currency_files:
        df = pd.read_csv(dir_crypto_coins + file)
        df['coin'] = file.split('_')[1].split('.')[0]
        data_frames.append(df)

    merged_df = pd.concat(data_frames, ignore_index=True)
    merged_df['market_cap'] = pd.to_numeric(merged_df['market_cap'], errors='coerce')
    merged_df['snapped_at'] = pd.to_datetime(merged_df['snapped_at'])
    merged_df.sort_values(by='snapped_at', inplace=True)

    target = 'market_cap'

    for lag_depth in range(1, 13):
        features = ['market_cap'] + [f'market_cap_lag_{lag}' for lag in range(1, lag_depth+1)]
        for lag in range(1, lag_depth+1):
            merged_df[f'market_cap_lag_{lag}'] = merged_df['market_cap'].shift(lag)

        merged_df.dropna(inplace=True)

        X = merged_df[features]
        y = merged_df[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        X_next_year = pd.DataFrame(index=[0])
        X_next_year['market_cap'] = merged_df['market_cap'].iloc[-1]

        for lag in range(1, lag_depth+1):
            X_next_year[f'market_cap_lag_{lag}'] = merged_df['market_cap'].shift(-lag).iloc[-1]

        X_next_year.fillna(0, inplace=True)

        next_year_predictions = model.predict(X_next_year)

        print(f"Прогнози на наступний рік з глибиною попередньої історії {lag_depth}:")
        print(next_year_predictions)

        predictions_train = model.predict(X_train)
        predictions_test = model.predict(X_test)

        rmse_train = np.sqrt(mean_squared_error(y_train, predictions_train))
        rmse_test = np.sqrt(mean_squared_error(y_test, predictions_test))

        print(f"RMSE on train set: {rmse_train}")
        print(f"RMSE on test set: {rmse_test}")

        plt.figure(figsize=(15, 10))
        plt.plot(merged_df['snapped_at'], merged_df['market_cap'], label='Фактическая рыночная капитализация', color='blue')
        plt.axvline(x=X_test.index[0], color='red', linestyle='--', label='Разделение поездов/тестов')
        plt.axvline(x=X_next_year.index[0], color='green', linestyle='--', label='Прогноз на следующий год')
        plt.title(f'Прогноз ринкової капіталізації з глибиною попередньої історії {lag_depth}')
        plt.xlabel('Дата')
        plt.ylabel('Ринкова капіталізація')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'images\\market_cap_forecast_lag_depth_{lag_depth}.png')
        plt.show()
