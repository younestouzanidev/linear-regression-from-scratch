# Linear Regression from Scratch

From-scratch implementations of univariate and multiple Linear Regression with Gradient Descent in Python and NumPy—built without Scikit-Learn to study numerical optimization, vectorization, and feature scaling.

## Project Structure
- `linear_regression_from_scratch.py` — Univariate linear regression (`w * x + b`), single-pass merged gradient computation, and configurable hyperparameters (`rate`, `max_iterations`, `epsilon`).
- `multiple_linear_regression.py` — Vectorized multiple & polynomial linear regression using matrix operations (`X @ w + b`, `X.T @ err / m`), Z-score normalization, and polynomial feature generation.

## Features
- **Raw Calculus & Vectorization:** Partial derivatives derived from first principles and computed without Python `for` loops using NumPy broadcasting and matrix multiplication.
- **Single-Pass Gradient Optimization:** Computes the prediction error vector once per iteration in `linear_regression_from_scratch.py` to avoid redundant work.
- **Adaptive Convergence:** Stops using an $\ell_\infty$-norm tolerance check ($\|\nabla J\|_\infty \le \epsilon$, i.e. all $|dw_j| \le \epsilon$ and $|db| \le \epsilon$) instead of blind fixed iterations, backed by a `max_iterations` safety cap.
- **Z-Score Normalization:** Centers and scales each feature column ($\mu = 0, \sigma = 1$) with `np.where` handling constant columns ($\sigma = 0$) to prevent `NaN` division.
- **Polynomial Features:** Dynamically builds $[x, x^2, \dots, x^d]$ columns via NumPy broadcasting so linear regression can fit non-linear curves.

## Tech Stack
- Python
- NumPy

## How to Run
```bash
python linear_regression_from_scratch.py
python multiple_linear_regression.py


Here's an updated README.md matching what's actually in both files now (clean, copy-paste ready):
Markdown
# Linear Regression from Scratch

From-scratch implementations of univariate and multiple Linear Regression with Gradient Descent in Python and NumPy—built without Scikit-Learn to study numerical optimization, vectorization, and feature scaling.

## Project Structure
- `linear_regression_from_scratch.py` — Univariate linear regression (`w * x + b`), single-pass merged gradient computation, and configurable hyperparameters (`rate`, `max_iterations`, `epsilon`).
- `multiple_linear_regression.py` — Vectorized multiple & polynomial linear regression using matrix operations (`X @ w + b`, `X.T @ err / m`), Z-score normalization, and polynomial feature generation.

## Features
- **Raw Calculus & Vectorization:** Partial derivatives derived from first principles and computed without Python `for` loops using NumPy broadcasting and matrix multiplication.
- **Single-Pass Gradient Optimization:** Computes the prediction error vector once per iteration in `linear_regression_from_scratch.py` to avoid redundant work.
- **Adaptive Convergence:** Stops using an $\ell_\infty$-norm tolerance check ($\|\nabla J\|_\infty \le \epsilon$, i.e. all $|dw_j| \le \epsilon$ and $|db| \le \epsilon$) instead of blind fixed iterations, backed by a `max_iterations` safety cap.
- **Z-Score Normalization:** Centers and scales each feature column ($\mu = 0, \sigma = 1$) with `np.where` handling constant columns ($\sigma = 0$) to prevent `NaN` division.
- **Polynomial Features:** Dynamically builds $[x, x^2, \dots, x^d]$ columns via NumPy broadcasting so linear regression can fit non-linear curves.

## Tech Stack
- Python
- NumPy

## How to Run
```bash
python linear_regression_from_scratch.py
python multiple_linear_regression.py
Roadmap

Implement Univariate Linear Regression & Gradient Descent

Implement Multiple Linear Regression (vectorized 
w
w
 and matrix 
X
X
)

Implement Feature Normalization (Z-score scaling)

Implement Polynomial Feature generation

Add predict() helper (reusing training 
μ
,
σ
μ,σ
) and NaN/divergence check

Apply the same single-pass gradient optimization and hyperparameter signature to multiple_linear_regression.py

Implement Logistic Regression (classification) & L2 Regularization

Write a C extension for gradient computation


Here's an updated README.md matching what's actually in both files now (clean, copy-paste ready):
Markdown
# Linear Regression from Scratch

From-scratch implementations of univariate and multiple Linear Regression with Gradient Descent in Python and NumPy—built without Scikit-Learn to study numerical optimization, vectorization, and feature scaling.

## Project Structure
- `linear_regression_from_scratch.py` — Univariate linear regression (`w * x + b`), single-pass merged gradient computation, and configurable hyperparameters (`rate`, `max_iterations`, `epsilon`).
- `multiple_linear_regression.py` — Vectorized multiple & polynomial linear regression using matrix operations (`X @ w + b`, `X.T @ err / m`), Z-score normalization, and polynomial feature generation.

## Features
- **Raw Calculus & Vectorization:** Partial derivatives derived from first principles and computed without Python `for` loops using NumPy broadcasting and matrix multiplication.
- **Single-Pass Gradient Optimization:** Computes the prediction error vector once per iteration in `linear_regression_from_scratch.py` to avoid redundant work.
- **Adaptive Convergence:** Stops using an $\ell_\infty$-norm tolerance check ($\|\nabla J\|_\infty \le \epsilon$, i.e. all $|dw_j| \le \epsilon$ and $|db| \le \epsilon$) instead of blind fixed iterations, backed by a `max_iterations` safety cap.
- **Z-Score Normalization:** Centers and scales each feature column ($\mu = 0, \sigma = 1$) with `np.where` handling constant columns ($\sigma = 0$) to prevent `NaN` division.
- **Polynomial Features:** Dynamically builds $[x, x^2, \dots, x^d]$ columns via NumPy broadcasting so linear regression can fit non-linear curves.

## Tech Stack
- Python
- NumPy

## How to Run
```bash
python linear_regression_from_scratch.py
python multiple_linear_regression.py
Roadmap

Implement Univariate Linear Regression & Gradient Descent

Implement Multiple Linear Regression (vectorized 
w
w
 and matrix 
X
X
)

Implement Feature Normalization (Z-score scaling)

Implement Polynomial Feature generation

Add predict() helper (reusing training 
μ
,
σ
μ,σ
) and NaN/divergence check

Apply the same single-pass gradient optimization and hyperparameter signature to multiple_linear_regression.py

Implement Logistic Regression (classification) & L2 Regularization

Write a C extension for gradient computation