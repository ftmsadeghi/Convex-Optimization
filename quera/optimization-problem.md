# optimization problem

## "Hello World" in CVXPY (10 points)

Exercise 4.1 from Boyd & Vandenberghe, Chapter 4: *"Hello World" in CVXPY*. Get the CVXPY example given in the book running, then formulate and solve the problem with the constraint $y \ge 1$ replaced by the constraint $y \ge 2$.

The textbook is freely available at <https://web.stanford.edu/~boyd/cvxbook/>; see also [`notebooks/cvxpy.ipynb`](../notebooks/cvxpy.ipynb).

## unconstrained problem (10 points)

For the unconstrained problem $\min_x f_0(x)$, where $f_0$ is convex and differentiable, the optimality condition is $\nabla f_0(x^*) = 0$.

Show that the analytic centre of a set of linear inequalities,

$$\min_x \; -\sum_{i=1}^{m} \log(b_i - a_i^T x),$$

can be reduced to an unconstrained problem of this form, with $f_0(x) = -\sum_{i=1}^{m} \log(b_i - a_i^T x)$ defined on its domain $\{x \mid a_i^T x < b_i, \; i = 1, \ldots, m\}$.

## Complex Least-norm Problem (10 points)

Consider the complex least-norm problem

$$\min_{x \in \mathbf{C}^n} \; \|x\|_2 \quad \text{subject to} \quad Ax = b,$$

where $A \in \mathbf{C}^{m \times n}$ and $b \in \mathbf{C}^m$. Show that it can be formulated as a real least-norm problem, and solve it in CVXPY in three ways:

1. with a complex variable;
2. as a real problem, by stacking the real and imaginary parts;
3. with a matrix variable.

Starter code given on Quera (blanks marked `...` to be completed):

```python
import cvxpy as cp
import numpy as np

# random problem data
np.random.seed(1)
m, n = 5, 10
A = np.random.randn(m, n) + 1j*np.random.randn(m, n)
b = np.random.randn(m) + 1j*np.random.randn(m)
```

```python
# 1. solve with complex variable
x = cp.Variable(n, complex=True)
objective = ...
constraints = ...
problem = cp.Problem(objective, constraints)
problem.solve()
print("Complex variable: optimal value", problem.value)
```

```python
# 2. solve as real problem
A_real = np.vstack([np.hstack([A.real, -A.imag]), np.hstack([A.imag, A.real])])
b_real = np.hstack([b.real, b.imag])

x_real = cp.Variable(2*n)
objective = ...
constraints = ...
problem = cp.Problem(objective, constraints)
problem.solve()
print("Real formulation: optimal value", problem.value)
```

```python
# 3. solve with matrix variable
X = cp.Variable((n, 2))
A_stacked = ...
b_stacked = ...
objective = ...
constraints = ...
problem = cp.Problem(objective, constraints)
problem.solve()
print("Matrix variable: optimal value", problem.value)
```
