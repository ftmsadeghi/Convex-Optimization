# Homework 3

## Eight queens puzzle (10 points)

Formulate the eight queens puzzle as a Boolean linear program and solve it with CVXPY: place 8 queens on an $8 \times 8$ chessboard so that no two queens attack each other (no two share a row, column or diagonal).

Starter code given on Quera:

```python
import cvxpy as cp
import numpy as np

n = 8
X = cp.Variable((n, n), boolean=True)

constraints = []
# exactly one queen in each row
for i in range(n):
    constraints.append(cp.sum(X[i, :]) == 1)
# exactly one queen in each column
for j in range(n):
    constraints.append(cp.sum(X[:, j]) == 1)

# --- your task: add the diagonal constraints ---
# (at most one queen on each diagonal, in both directions)

# feasibility problem (no objective)
problem = cp.Problem(cp.Minimize(0), constraints)
problem.solve(solver=cp.ECOS_BB)
print("Status:", problem.status)

if X.value is not None:
    board = np.round(X.value).astype(int)
    print(board)
    # visualise the board
    import matplotlib.pyplot as plt
    plt.imshow(1 - board, cmap="Greys")
    plt.xticks(range(n))
    plt.yticks(range(n))
    plt.grid()
    plt.show()
```

## mnist (15 points)

Using the logistic regression model from the lessons:

1. Solve the logistic regression problem with $\ell_1$ and $\ell_2$ regularisation on the MNIST data.
2. Report the results and plot 10 of the misclassified images.
3. Compare the two regularisers.

Related notebooks: [`notebooks/Logistic_regression_cvxpy.ipynb`](../notebooks/Logistic_regression_cvxpy.ipynb), [`notebooks/logistic_regression_sklearn.ipynb`](../notebooks/logistic_regression_sklearn.ipynb).

## 2d Lasso (10 points)

Use CVXPY and the two-dimensional lasso (fused lasso) problem to denoise an image:

$$\min_w \; \frac{1}{2} \sum_{i=1}^{n} (y_i - w_i)^2 + \lambda \sum_{(i,j) \in E} |w_i - w_j|$$

where $E$ is the set of all undirected edges connecting horizontally or vertically adjacent pixels — $(i,j) \in E$ if and only if pixel $i$ is immediately left, right, above or below pixel $j$.

Load the image ([`homework/photos/three.png`](../homework/photos/three.png)) into a variable `img`, add noise, and solve with $y = $ `noisy_img` and $\lambda = 21$. Helper code given on Quera:

```python
def noise_like(shape, mean=0, sigma=15):
    return np.random.normal(loc=mean, scale=sigma, size=shape)

noisy_img = img + noise_like(img.shape, sigma=15)
```

```python
def compare_img(img1, img2):
    fig, axis = plt.subplots(ncols=2, figsize=(8, 6))
    axis[0].imshow(img1, cmap=plt.cm.Greys_r)
    axis[0].set_title("Original image")
    axis[0].axis('off')
    axis[1].imshow(img2, cmap=plt.cm.Greys_r)
    axis[1].set_title("Image with noise")
    axis[1].axis('off')

compare_img(img, noisy_img)
```

Finally plot the original, noisy and denoised images together:

```python
def compare_all(original, with_noise, denoised):
    fig, axis = plt.subplots(ncols=3, figsize=(10, 8))
    axis[0].imshow(original, cmap=plt.cm.Greys_r)
    axis[0].set_title("Original image")
    axis[0].axis('off')
    axis[1].imshow(with_noise, cmap=plt.cm.Greys_r)
    axis[1].set_title("Image with noise")
    axis[1].axis('off')
    axis[2].imshow(denoised, cmap=plt.cm.Greys_r)
    axis[2].set_title("2D LASSO")
    axis[2].axis('off')

compare_all(img, noisy_img, theta.value)
```

## Definition of convexity (15 points)

The same Boyd & Vandenberghe Chapter 2 exercises as in [Homework 2](homework-2.md) (2.1, 2.2, 2.5, 2.8), repeated here for 15 points.
