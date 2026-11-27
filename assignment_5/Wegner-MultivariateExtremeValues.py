import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
import scipy.stats as stats

df = pd.read_csv('xyz.csv')
data = df.to_numpy()

x_array = np.array(df.iloc[:, 0])
y_array = np.array(df.iloc[:, 1])
z_array = np.array(df.iloc[:, 2])

def seven_outliers(arr, k = 7):
    arr = np.asarray(arr)
    mean = arr.mean()
    dev = arr - mean
    idx = np.argsort(np.abs(dev))[-k:][::-1]
    return pd.DataFrame({
        'index': idx,
        'value': arr[idx],
        'end': np.where(dev[idx] > 0, 'upper', 'lower')
    })

x_outliers = seven_outliers(x_array)
y_outliers = seven_outliers(y_array)
z_outliers = seven_outliers(z_array)

data_mean = np.mean(data, axis = 0)
s_inv = np.linalg.inv(np.cov(data, rowvar = False))
maha_distances = np.array([
    mahalanobis(row, data_mean, s_inv)
    for row in data
])
maha_outliers = seven_outliers(maha_distances)


rv = stats.chi2(df = 3)
probs = np.array([1 - rv.cdf(maha_outliers ** 2)])