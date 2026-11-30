import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
import scipy.stats as stats


def seven_outliers_1D(arr, k = 7):
    arr = np.asarray(arr)
    mean = arr.mean()
    std = arr.std()
    dev = arr - mean
    idx = np.argsort(np.abs(dev))[-k:][::-1]
    return pd.DataFrame({
        'index': idx,
        'value': arr[idx],
        'deviation': dev[idx],
        'end': np.where(dev[idx] > 0, 'upper', 'lower'),
        'prob x ≤ X': stats.norm.cdf(arr[idx], mean, std),
        'prob x > X': 1 - stats.norm.cdf(arr[idx], mean, std)
    })

def seven_outliers_maha(arr, k = 7):
    arr = np.asarray(arr)
    mean = arr.mean()
    dev = arr - mean
    idx = np.argsort(np.abs(dev))[-k:][::-1]
    rv = stats.chi2(df = 3)
    
    return pd.DataFrame({
        'index': idx,
        'value': arr[idx],
        'deviation': dev[idx],
        'prob \'belongs\'': 1 - rv.cdf(arr[idx] ** 2),
        'prob outlier': rv.cdf(arr[idx] ** 2),
    })

df = pd.read_csv('xyz.csv')
data = df.to_numpy()

x_array = np.array(df.iloc[:, 0])
y_array = np.array(df.iloc[:, 1])
z_array = np.array(df.iloc[:, 2])

data_mean = np.mean(data, axis = 0)
s_inv = np.linalg.inv(np.cov(data, rowvar = False))
maha_array = np.array([
    mahalanobis(row, data_mean, s_inv)
    for row in data
])

maha_outliers = seven_outliers_maha(maha_array)

x_outliers = seven_outliers_1D(x_array)
y_outliers = seven_outliers_1D(y_array)
z_outliers = seven_outliers_1D(z_array)
