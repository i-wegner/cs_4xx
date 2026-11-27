import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
import scipy.stats as stats

df = pd.read_csv('xyz.csv')
data = df.to_numpy()

x_array = np.array(df.iloc[:, 0])
y_array = np.array(df.iloc[:, 1])
z_array = np.array(df.iloc[:, 2])

# function to return the top 7 outliers in an array
# input must be np.array
def seven_outliers(arr):
    n = 0
    m = len(arr) - 1
    idx = []
    arr_mean = arr.mean()
    arr = np.sort(arr)
    outliers = []

    for _ in range(7):
        if abs(arr_mean - arr[0]) > abs(arr_mean - arr[-1]):
            outliers.append(arr[0])
            idx.append(n)
            n += 1
            arr = np.delete(arr, 0)
        else:
            outliers.append(arr[-1])
            idx.append(m)
            m -= 1
            arr = np.delete(arr, -1)

    outliers = [float(x) for x in outliers]
    return np.array(outliers)
    #return idx

x_outliers = seven_outliers(x_array)
y_outliers = seven_outliers(y_array)
z_outliers = seven_outliers(z_array)

print('\nTop 7 outliers in the (X):', *x_outliers, sep = '\n')
print('\nTop 7 outliers in the (Y):', *y_outliers, sep = '\n')
print('\nTop 7 outliers in the (Z):', *z_outliers, sep = '\n')

data_mean = np.mean(data, axis = 0)
s_inv = np.linalg.inv(np.cov(data, rowvar = False))
maha_distances = np.array([
    mahalanobis(row, data_mean, s_inv)
    for row in data
])

maha_outliers = seven_outliers(maha_distances)
print('\nTop 7 outliers (Mahalanobis):', *maha_outliers, sep = '\n')

rv = stats.chi2(df = 3)
probs = np.array([1 - rv.cdf(maha_outliers ** 2)])
print(probs)