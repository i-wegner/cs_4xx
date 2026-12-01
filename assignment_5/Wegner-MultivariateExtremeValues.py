import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
import scipy.stats as stats

def seven_outliers_1D(df, k = 7):
    x_arr = np.array(df.iloc[:, 0])
    x_mean = x_arr.mean()
    x_std = x_arr.std()
    x_dev = x_arr - x_mean
    x_idx = np.argsort(np.abs(x_dev))[-k:][::-1]
    x_cdf = stats.norm.cdf(x_arr[x_idx], x_mean, x_std)

    y_arr = np.array(df.iloc[:, 1])
    y_mean = y_arr.mean()
    y_std = y_arr.std()
    y_dev = y_arr - y_mean
    y_idx = np.argsort(np.abs(y_dev))[-k:][::-1]
    y_cdf = stats.norm.cdf(y_arr[y_idx], y_mean, y_std)
    
    z_arr = np.array(df.iloc[:, 2])
    z_mean = z_arr.mean()
    z_std = z_arr.std()
    z_dev = z_arr - z_mean
    z_idx = np.argsort(np.abs(z_dev))[-k:][::-1]
    z_cdf = stats.norm.cdf(z_arr[z_idx], z_mean, z_std)

    x_df = pd.DataFrame({
        'x value': x_arr[x_idx],
        'y value': df.iloc[x_idx, 1],
        'z value': df.iloc[x_idx, 2],
        'deviation': x_dev[x_idx],
        'end': np.where(x_dev[x_idx] > 0, 'upper', 'lower'),
        'prob x <= X': x_cdf,
        'prob x > X': 1 - x_cdf,
        'smaller * 2': 2 * np.minimum(x_cdf, 1 - x_cdf)
    })
    y_df = pd.DataFrame({
            'x value': df.iloc[y_idx, 0],
            'y value': y_arr[y_idx],
            'z value': df.iloc[y_idx, 2],
            'deviation': y_dev[y_idx],
            'end': np.where(y_dev[y_idx] > 0, 'upper', 'lower'),
            'prob x <= X': y_cdf,
            'prob x > X': 1 - y_cdf,
            'smaller * 2': 2 * np.minimum(y_cdf, 1 - y_cdf)
        })
    z_df = pd.DataFrame({
            'x value': df.iloc[z_idx, 0],
            'y value': df.iloc[z_idx, 1],
            'z value': z_arr[z_idx],
            'deviation': z_dev[z_idx],
            'end': np.where(z_dev[z_idx] > 0, 'upper', 'lower'),
            'prob x <= X': z_cdf,
            'prob x > X': 1 - z_cdf,
            'smaller * 2': 2 * np.minimum(z_cdf, 1 - z_cdf)
        })
    return x_df, y_df, z_df

def seven_outliers_maha(df, k = 7):
    data = df.to_numpy()
    data_mean = np.mean(data, axis = 0)
    s_inv = np.linalg.inv(np.cov(data, rowvar = False))
    maha_array = np.array([
        mahalanobis(row, data_mean, s_inv) for row in data
    ])
    idx = np.argsort(maha_array)[-k:][::-1]
    rv = stats.chi2(df.shape[1])
    
    return pd.DataFrame({
        'x coordinate': df.iloc[idx, 0],
        'y coordinate' : df.iloc[idx, 1],
        'z coordinate': df.iloc[idx, 2],
        'deviation': maha_array[idx],
        'prob \'belongs\'': 1 - rv.cdf(maha_array[idx] ** 2),
        'prob outlier': rv.cdf(maha_array[idx] ** 2),
    })

df = pd.read_csv('xyz.csv')

x_outliers, y_outliers, z_outliers = seven_outliers_1D(df)
maha_outliers = seven_outliers_maha(df)

with open('wegner-multivariate-top-outliers.txt', 'w') as file:
    print(f'Top 7 X outliers\n {x_outliers.to_string()}\n', file = file)
    print(f'Top 7 Y outliers\n {y_outliers.to_string()}\n', file = file)
    print(f'Top 7 Z outliers\n {z_outliers.to_string()}\n', file = file)
    print(f'Top 7 Maha outliers\n {maha_outliers.to_string()}\n', file = file)
    for name, d in [('X', x_outliers), ('Y', y_outliers), ('Z', z_outliers)]:
        overlap = maha_outliers[maha_outliers.index.isin(d.index)]
        print(f'Mahalanobis outliers also in top 7 {name}:', file = file)
        print(overlap.to_string() if not overlap.empty else '  (none)', file = file)
        print(file = file)