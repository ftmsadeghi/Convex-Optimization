# Convex Optimization

Materials and implementations from the convex optimization course taught by Prof. Mohammad Reza Eslahchi at Tarbiat Modares University, where I was the teaching assistant.

## Contents

### Notebooks

- [`notebooks/cvxpy.ipynb`](notebooks/cvxpy.ipynb) — Introduction to CVXPY: least-squares and linear-programming examples, and linear regression compared with scikit-learn.
- [`notebooks/Logistic_regression_cvxpy.ipynb`](notebooks/Logistic_regression_cvxpy.ipynb) — ℓ₁-regularised logistic regression formulated and solved with CVXPY.
- [`notebooks/logistic_regression_sklearn.ipynb`](notebooks/logistic_regression_sklearn.ipynb) — Logistic regression with scikit-learn on a synthetic classification dataset.
- [`notebooks/regression.ipynb`](notebooks/regression.ipynb) — Linear regression on synthetic data, plotted with Matplotlib.

### Coursework

- [`illumination-problem/`](illumination-problem/) — The illumination problem: choosing lamp powers to illuminate a set of patches. Includes [`T1_Illumination.ipynb`](illumination-problem/T1_Illumination.ipynb), the data in [`data/illum_data.csv`](illumination-problem/data/illum_data.csv), and a figure in [`imgs/`](illumination-problem/imgs/).
- [`homework/`](homework/) — Homework materials, including [`T2_regression.ipynb`](homework/T2_regression.ipynb) (ridge regression on scikit-learn's diabetes dataset, comparing CVXPY with scikit-learn), [`Definition of convexity.png`](<homework/Definition of convexity.png>), and images in [`photos/`](homework/photos/).

### Quera course materials

I have archived the lessons and assignments I posted on Quera for «بهینه‌سازی در علوم داده» (Optimization in Data Science) in [`quera/`](quera/):

- [`quera/lessons.md`](quera/lessons.md) — My five lessons: Introduction (مقدمات), cvxpy, Regression, logistic regression and Project (پروژه), with links to my notebooks and to the Boyd & Vandenberghe / Stanford EE364A slides we followed.
- [`quera/homework-1.md`](quera/homework-1.md) — Illumination Problem; affine set.
- [`quera/homework-2.md`](quera/homework-2.md) — Regularisation (ridge regression notebook); Definition of convexity (Boyd & Vandenberghe, Chapter 2 exercises).
- [`quera/homework-3.md`](quera/homework-3.md) — Eight queens; mnist (logistic regression); 2d Lasso (image denoising); Definition of convexity.
- [`quera/optimization-problem.md`](quera/optimization-problem.md) — 'Hello World' in CVXPY; unconstrained problem; Complex Least-norm Problem.

## Tools

I used Python, CVXPY and scikit-learn (Jupyter notebooks).
