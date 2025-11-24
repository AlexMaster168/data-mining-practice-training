import pandas as pd
import matplotlib.pyplot as plt
import os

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
    merged_df['total_volume'] = pd.to_numeric(merged_df['total_volume'], errors='coerce')
    correlation_matrix = merged_df.pivot_table(index='snapped_at', columns='coin', values='total_volume').corr()

    print(correlation_matrix)

    plt.figure(figsize=(15, 10))
    for coin in currency_files:
        coin_name = coin.split('_')[1].split('.')[0]
        plt.figure()
        plt.plot(merged_df[merged_df['coin'] == coin_name]['snapped_at'],
                 merged_df[merged_df['coin'] == coin_name]['total_volume'])
        plt.title(f'Загальний обсяг {coin_name}')
        plt.xlabel('Дата')
        plt.ylabel('Загальний обсяг')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'images\\total_volume_{coin_name}.png')
        plt.close()

    correlation_matrix.to_csv('datasets\\total_volume_correlation.csv')
