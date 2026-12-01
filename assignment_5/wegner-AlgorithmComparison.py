import time
import numpy as np
from pyod.utils.data import generate_data
from pyod.models import knn, abod, lof

def fit_score(model, X, y):
    start = time.process_time()
    model.fit(X)
    elapsed = time.process_time() - start

    predicted = np.asarray(model.labels_)
    actual = np.asarray(y)
    tp = np.sum((predicted == 1) & (actual == 1))
    fp = np.sum((predicted == 1) & (actual == 0))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return elapsed, precision

rand_state = 200514620
results = []
feature_counts = [2, 5, 20, 50, 100]
row_counts = [1000, 10000, 100000]
neighbour_counts = [20, 200, 2000]

for n_features in feature_counts:
    for n_rows in row_counts:
        X, y = generate_data(n_train = n_rows, n_features = n_features, train_only = True, random_state = rand_state)

        knn_model = knn.KNN()
        abod_model = abod.ABOD(method = 'fast')

        knn_time, knn_precision = fit_score(knn_model, X, y)
        abod_time, abod_precision = fit_score(abod_model, X, y)
        
        results.append(
            f"Dataset: {n_rows} rows, {n_features} features\n"
            f"KNN  - Time: {knn_time:.4f}s, Precision: {knn_precision:.4f}\n"
            f"ABOD - Time: {abod_time:.4f}s, Precision: {abod_precision:.4f}\n"
            f"{'-' * 50}\n"
        )

with open("wegner-algorithm-comparison.txt", "w") as file:
    file.writelines(results)

# Conclusion:
# KNN was faster and across every test, and at least as accurate.
# Both algorithms resulted in exceptional accuracy, and as the number of features increased
# the difference in execution time got much smaller

for n_rows in row_counts:
    X, y = generate_data(
        n_train = n_rows,
        n_features = 3,
        train_only = True,
        random_state = rand_state
    )
    for k in neighbour_counts:
        if k > n_rows:
            continue
        lof_model = lof.LOF(n_neighbors = k)
        lof_time, lof_precision = fit_score(lof_model, X, y)

        results.append(
            f"Dataset: {n_rows} rows, 3 features, {k} neighbours\n"
            f"LOF  - Time: {lof_time:.4f}s, Precision: {lof_precision:.4f}\n"
            f"{'-' * 50}\n"
        )

with open("wegner-algorithm-comparison.txt", "a") as file:
    file.writelines(results[len(feature_counts) * len(row_counts):])

# Conclusion:
# LOF execution time increased as the number of rows and neighbours increased.
# Precision varied significantly depending on the number of neighbours.
# The experiments produced relatively poor precision; however, LOF's precision
# was inconsistent, and increasing the number of neighbours did not consistently improve accuracy.