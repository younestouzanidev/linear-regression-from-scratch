import numpy as np

houses = np.array([
    #surface_m2, bedrooms, floors, age_years
    [65.0,       2.0,      1.0,    15.0],
    [80.0,       2.0,      1.0,     5.0],
    [95.0,       3.0,      2.0,    12.0],
    [110.0,      3.0,      1.0,    20.0],
    [130.0,      4.0,      2.0,     8.0],
    [150.0,      4.0,      3.0,     3.0],
    [72.0,       2.0,      2.0,    25.0],
    [180.0,      5.0,      2.0,    10.0],
])

prices = np.array([790.0, 970.0, 1240.0, 1210.0, 1660.0, 1920.0, 860.0, 2190.0])

def zscore_normalize(x):
    m=x.shape[0]
    mean = np.sum(x,axis=0)/m
    std_dev = ((np.sum((x-mean)**2, axis=0))/m)**(1/2)
    std_safe = np.where(std_dev == 0, 1.0, std_dev)
    x_norm = (x - mean) / std_safe
    return (x_norm, mean, std_dev)

def add_poly_feature(x, degree) :
    powers=np.arange(1, degree+1)
    x_poly = x.reshape(-1,1)**powers
    return x_poly

houses_hybrid = np.c_[add_poly_feature(houses[:,0], 2),houses [:,1:]]

def compute_cost(x, y, w, b) :
    # number of training examples
    m = x.shape[0]
    # model function
    f_wb =x@w + b
    cost = (f_wb - y)**2
    cost_sum =np.sum(cost)
    final_cost = (1 / (2 * m)) * cost_sum 

    return final_cost

def gradient_descent(x, y) :
    w=np.zeros(x.shape[1])
    b=0
    m=x.shape[0]
    rate = 0.1

    def derivative_w(x,y,w,b) :
        f_wb = x@w + b
        sum_formula = x.T@(f_wb - y)
        derivative_w = sum_formula/m
        return derivative_w
    
    def derivative_b(x,y,w,b) :
        f_wb = x@w + b
        sum_formula = (f_wb - y)
        sigma_sum = np.sum(sum_formula)
        derivative_b = sigma_sum/m
        return derivative_b

    iterations = 0
    max_iterations = 50000
    epsilon = 1e-5
    dw = derivative_w(x, y, w, b)
    db = derivative_b(x, y, w, b)
    
    while (np.any(np.abs(dw) > epsilon) or abs(db) > epsilon) and iterations < max_iterations:
            
            w = w - rate * dw
            b = b - rate * db
    
            # 3. REFRESH dw and db for the next check!
            dw = derivative_w(x, y, w, b)
            db = derivative_b(x, y, w, b)
            iterations += 1
    
    if iterations >= max_iterations : print("Reached max iterations before converging : learning rate is too small")
    else : print(f"Converged succesfully in {iterations} steps")    
    
    final_cost = compute_cost(x, y, w, b)
    
    return w, b, final_cost

x_norm, mean, std_dev = zscore_normalize(houses)
w, b, cost = gradient_descent(x_norm, prices)
print("w:", w, "\nb:", b, "\ncost:", cost)