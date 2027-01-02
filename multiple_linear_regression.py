import numpy as np

houses = np.array([
    # surface_m2, bedrooms, floors, age_years
    [65.0,        2.0,      1.0,    15.0],
    [80.0,        2.0,      1.0,     5.0],
    [95.0,        3.0,      2.0,    12.0],
    [110.0,       3.0,      1.0,    20.0],
    [130.0,       4.0,      2.0,     8.0],
    [150.0,       4.0,      3.0,     3.0],
    [72.0,        2.0,      2.0,    25.0],
    [180.0,       5.0,      2.0,    10.0],
])

prices = np.array([790.0, 970.0, 1240.0, 1210.0, 1660.0, 1920.0, 860.0, 2190.0])


def zscore_normalize(x):
    m = x.shape[0]
    mean = np.sum(x, axis=0) / m
    std_dev = (np.sum((x - mean) ** 2, axis=0) / m) ** 0.5
    std_safe = np.where(std_dev == 0, 1.0, std_dev)
    x_norm = (x - mean) / std_safe
    return x_norm, mean, std_dev


def add_poly_feature(x, degree):
    powers = np.arange(1, degree + 1)
    return x.reshape(-1, 1) ** powers


houses_hybrid = np.c_[add_poly_feature(houses[:, 0], 2), houses[:, 1:]]


def compute_cost(x, y, w, b):
    m = x.shape[0]
    err = (x @ w + b) - y
    return np.sum(err ** 2) / (2 * m)


def gradient_descent(x, y, rate=0.1, max_iterations=50000, epsilon=1e-5):
    w = np.zeros(x.shape[1])
    b = np.mean(y)
    m = x.shape[0]

    def compute_gradients(x, y, w, b, m):
        err = (x @ w + b) - y
        dw = (x.T @ err) / m
        db = np.sum(err) / m
        return dw, db

    dw, db = compute_gradients(x, y, w, b, m)
    iterations = 0

    while (np.any(np.abs(dw) > epsilon) or abs(db) > epsilon) and iterations < max_iterations:
        w = w - rate * dw
        b = b - rate * db
        dw, db = compute_gradients(x, y, w, b, m)
        iterations += 1

    if iterations >= max_iterations:
        print(f"Reached max iterations ({max_iterations}) before converging. Try adjusting rate, max_iterations, or epsilon.")
    else:
        print(f"Converged successfully in {iterations} steps")

    final_cost = compute_cost(x, y, w, b)
    return w, b, final_cost


x_norm, mean, std_dev = zscore_normalize(houses_hybrid)
w, b, cost = gradient_descent(x_norm, prices)
print("w:", w, "\nb:", b, "\ncost:", cost)