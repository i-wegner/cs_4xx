import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis

df = pd.read_csv('xyz.csv')

x_array = np.array(df.iloc[:, 0])
y_array = np.array(df.iloc[:, 1])
z_array = np.array(df.iloc[:, 2])

def one_D_outliers(arr):
    arr_mean = arr.mean()
    arr = np.sort(arr)
    outliers = []

    for _ in range(7):
        if abs(arr_mean - arr[0]) > abs(arr_mean - arr[-1]):
            outliers.append(arr[0])
            arr = np.delete(arr, 0)
        else:
            outliers.append(arr[-1])
            arr = np.delete(arr, -1)

    outliers = [float(x) for x in outliers]
    return outliers

x_outliers = one_D_outliers(x_array)
y_outliers = one_D_outliers(y_array)
z_outliers = one_D_outliers(z_array)

print('\nTop 7 outliers in the x dimension:', *x_outliers, sep='\n')
print('\nTop 7 outliers in the y dimension:', *y_outliers, sep='\n')
print('\nTop 7 outliers in the z dimension:', *z_outliers, sep='\n')