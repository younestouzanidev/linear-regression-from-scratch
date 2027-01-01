import numpy as np

# houses sizes in hundred meters
x_train = np.array([0.8, 1.0, 0.6, 1.2, 2, 1.6 ])
# houses prices in thousands of  mad
y_train = np.array([45, 60, 40, 80, 120, 100])


def compute_cost(x, y, w, b) :
    # number of training examples
    m = x.shape[0]
    # model function
    f_wb = w*x + b
    cost = (f_wb - y)**2
    cost_sum =np.sum(cost)
    final_cost = (1 / (2 * m)) * cost_sum 

    return final_cost


def gradient_descent(x, y, rate=0.1, max_iterations=50000, epsilon=1e-5) :
    w=0
    b=0
    m = x.shape[0];

    #Partial derivatives
    def compute_gradients(x, y, w, b, m):
        err = (w * x + b) - y
        dw = np.sum(err * x) / m
        db = np.sum(err) / m
        return dw, db

    dw,db = compute_gradients(x, y, w, b, m)

    iterations = 0

    while (abs(dw) > epsilon or abs(db) > epsilon) and iterations < max_iterations:
        
        w = w - rate * dw
        b = b - rate * db

        # 3. REFRESH dw and db for the next check!
        dw,db = compute_gradients(x, y, w, b, m)
        iterations += 1

    if iterations >= max_iterations: print(f"Reached max iterations ({max_iterations}) before converging. Try adjusting rate, max_iterations, or epsilon.")
    else : print(f"Converged successfully in {iterations} steps")    

    final_cost = compute_cost(x, y, w, b)

    return w, b, final_cost



final_w, final_b, final_cost = gradient_descent(x_train, y_train)

print(f"Optimal w : {final_w:.2f}")
print(f"Optimal b : {final_b:.2f}")
print(f"Cost      : {final_cost:.4f}")