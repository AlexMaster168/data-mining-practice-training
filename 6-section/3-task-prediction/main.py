import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dm_library as dm
import os

if __name__ == '__main__':
    MONTH = 30.5
    months = 15
    days = int(MONTH * months)
    COL_NO = 1
    if_full = False

    dir_crypto_coins = 'datasets\\crypto_coins\\'
    currency_files = ['0_bitcoin.csv', '1_ethereum.csv', '2_tether.csv', '3_bnb_usd.csv',
                      '4_solana.csv', '5_lido_staked.csv', '6_xrp.csv', '7_usdc.csv',
                      '8_dodecoin.csv', '9_cardano.csv']

    if not os.path.exists('images'):
        os.makedirs('images')
    if not os.path.exists('prediction'):
        os.makedirs('prediction')

    for currency_file in currency_files:
        df = pd.read_csv(dir_crypto_coins + currency_file)

        col = list([column for column in df])
        columns = len(col)

        y01 = dm.changing_types(col[COL_NO], df, False).astype(np.float64)
        N1 = len(y01)
        if if_full:
            days = N1

        future = 30
        history_depths = [50, 100, 200]

        for depth in history_depths:
            y_all = y01[-days:-future-depth]
            days_all = len(y_all)
            day_all = np.arange(days_all)

            y_past = y_all[:days_all-future]
            t_past = day_all[:days_all-future]
            n_past = len(y_past)

            y_future = y_all[-future:]
            t_future = day_all[-future:]
            n_future = len(y_future)

            years_past = n_past / 365
            f = t_past/years_past

            f_cutoff = 10
            cutoff = int(f_cutoff * years_past)
            y_tr0 = dm.LF_trend(y_past,cutoff)
            ddy, a, n_opt, y_opt = dm.structure_ident_LFF(t_past,y_past,y_tr0, 10, 11/13)

            plt.figure()
            plt.rc('font', size= 9)
            plt.rcParams['font.family']='Times New Roman'

            plt.subplot(2,1,1)
            plt.plot(t_past,y_past,'b-', linewidth=1.0, label= 'попередня історія')
            plt.plot(t_future,y_future,'r-', linewidth=1.0, label= 'участок прогнозу')
            plt.plot(t_past,y_tr0,'g-',linewidth=1.0, label= 'тренд після фільтрації ФНЧ, Fcutoff = '+ str(f_cutoff)+ ' циклів/рік')
            plt.legend()
            plt.grid(True)

            plt.subplot(2,1,2)
            plt.plot(t_past,y_past,'b-', linewidth=1.0, label= 'попередня історія')
            plt.plot(t_future,y_future,'r-', linewidth=1.0, label= 'участок прогнозу')
            s0 = 'результат структурної ідентифікації, n_opt=' + str(n_opt)
            plt.plot(t_past, y_opt,'m-',linewidth=1.0, label= s0)
            s = 'дні ретроспективи (валюта: ' + currency_file
            s+= '; параметр: ' + col[COL_NO] + ')'
            plt.xlabel(s)
            plt.legend()
            plt.grid(True)

            plt.savefig(f'images/{currency_file[:-4]}_prediction_depth_{depth}.png')
            plt.close()

            prediction_df = pd.DataFrame({
                't_future': t_future,
                'y_future_predicted': y_opt[-future:]
            })
            prediction_df.to_csv(f'prediction/{currency_file[:-4]}_prediction_depth_{depth}.csv', index=False)
