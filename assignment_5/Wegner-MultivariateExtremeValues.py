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
        'index': x_idx,
        'x value': x_arr[x_idx],
        'y value': df.iloc[x_idx, 1],
        'z value': df.iloc[x_idx, 2],
        'deviation': x_dev[x_idx],
        'end': np.where(x_dev[x_idx] > 0, 'upper', 'lower'),
        'prob x ≤ X': x_cdf,
        'prob x > X': 1 - x_cdf,
        'smaller * 2': 2 * np.minimum(x_cdf, 1 - x_cdf)
    })
    y_df = pd.DataFrame({
            'index': y_idx,
            'x value': df.iloc[y_idx, 0],
            'value': y_arr[y_idx],
            'z value': df.iloc[y_idx, 2],
            'deviation': y_dev[y_idx],
            'end': np.where(y_dev[y_idx] > 0, 'upper', 'lower'),
            'prob x ≤ X': y_cdf,
            'prob x > X': 1 - y_cdf,
            'smaller * 2': 2 * np.minimum(y_cdf, 1 - y_cdf)
        })
    z_df = pd.DataFrame({
            'index': z_idx,
            'x value': df.iloc[z_idx, 0],
            'y value': df.iloc[z_idx, 1],
            'z value': z_arr[z_idx],
            'deviation': z_dev[z_idx],
            'end': np.where(z_dev[z_idx] > 0, 'upper', 'lower'),
            'prob x ≤ X': z_cdf,
            'prob x > X': 1 - z_cdf,
            'smaller * 2': 2 * np.minimum(z_cdf, 1 - z_cdf)
        })
    return x_df, y_df, z_df

def seven_outliers_maha(data, k = 7):
    data = np.asarray(data)
    data_mean = np.mean(data, axis = 0)
    s_inv = np.linalg.inv(np.cov(data, rowvar = False))
    maha_array = np.array([
        mahalanobis(row, data_mean, s_inv) for row in data # returns the distance from mean
    ])

    #dev = maha_array - mean
    idx = np.argsort(np.abs(maha_array))[-k:][::-1]
    rv = stats.chi2(df = 3)
    
    return pd.DataFrame({
        'index': idx,
        'x coordinate': 1,
        'y coordinate' : 1,
        'z coordinate': 1,
        'deviation': maha_array[idx],
        'prob \'belongs\'': 1 - rv.cdf(maha_array[idx] ** 2),
        'prob outlier': rv.cdf(maha_array[idx] ** 2),
    })

df = pd.read_csv('xyz.csv')
c = [0, 1, 5]
print(f'vector:\n{df.loc[c]}\n')
print(f'iloc:\n{df['X'][c]}')

data = df.to_numpy()

x_outliers, y_outliers, z_outliers = seven_outliers_1D(df)
print(x_outliers)
print(y_outliers)
print(z_outliers)
maha_outliers = seven_outliers_maha(data)

with open('wegner-multivariate-top-outliers.txt', 'w') as file:
    file.write(f'{x_outliers}\n')
    file.write(f'{y_outliers}\n')
    file.write(f'{z_outliers}\n')
    file.write(f'{maha_outliers}')


""" 
print('\nTop 7 outliers in the (X):', *x_outliers, sep = '\n')
print('\nTop 7 outliers in the (Y):', *y_outliers, sep = '\n')
print('\nTop 7 outliers in the (Z):', *z_outliers, sep = '\n') """