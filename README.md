# Backtracking Line Search in C++: Steepest Descent and Newton Methods

A C++ implementation of an unconstrained nonlinear optimization solver ($\min_{x \in \mathbb{R}^2} f(x)$) combining **Steepest Descent** and **Newton** search directions with **Backtracking Line Search** (Nocedal & Wright Algorithm) and the **Armijo sufficient decrease condition**.

The solver evaluates analytical objective values, gradients, and lower-triangular Hessians (`order = 0, 1, 2`) on classic benchmark functions across multiple starting points, with positive-definiteness verification and automatic steepest-descent fallback for the $2 \times 2$ Hessian.

---

## Key Features

- **Line Search Optimization Driver (`ls_backtracking`):** Runs up to `max_iter` iterations, stopping with `exit_code = 0` when $\|\nabla f(x_k)\|_2 \le \text{tol}$, `exit_code = 1` when `max_iter` is reached, or `exit_code = 2` if a non-descent direction ($\nabla f_k^T p_k \ge 0$) is encountered.
- **Backtracking Line Search (`backtracking`):** Starts from initial step length $\alpha_0$ (`bt_alpha`) and repeatedly shrinks $\alpha \leftarrow \rho \alpha$ (`bt_rho`) until the Armijo condition
  $$f(x_k + \alpha p_k) \le f(x_k) + c \, \alpha \, \nabla f(x_k)^T p_k$$
  is satisfied (with a floor guard at $\alpha < 10^{-16}$).
- **Steepest Descent (`steepest_descent`):** Computes the negative gradient direction $p_k = -\nabla f(x_k)$.
- **Newton Direction with Positive-Definiteness Check (`newton_direction`):** Uses the stored lower-triangular $2 \times 2$ Hessian $[H_{11}, H_{21}, H_{22}]$ to check $H_{11} > 0$ and $\det(H) = H_{11}H_{22} - H_{21}^2 > 0$. When positive definite, it solves $p_k = -H_k^{-1}\nabla f_k$ analytically; otherwise (`is_pd = false`), it falls back to steepest descent.
- **Analytical Benchmark Evaluators:** Provides `himmelblau` and `rosenbrock` evaluators supporting `order = 0` ($f$), `order = 1` ($f, \nabla f$), and `order = 2` ($f, \nabla f, \nabla^2 f$).

---

## Benchmark Test Functions

1. **Himmelblau Function:**
   $$f(x_1, x_2) = (x_1^2 + x_2 - 11)^2 + (x_1 + x_2^2 - 7)^2$$
2. **Rosenbrock Function:**
   $$f(x_1, x_2) = (1 - x_1)^2 + 100(x_2 - x_1^2)^2$$

---

## Default Parameters & Test Suite

The test driver in `main()` runs four benchmark suites across **7 starting points** (`[-0.270845, -0.923039]`, `[3.0, -1.0]`, `[4.0, 2.0]`, `[0.0, 0.0]`, `[2.0, 3.0]`, `[10.0, 20.0]`, and `[-50.0, 120.0]`):

- **Himmelblau** with **Steepest Descent** (`method = "steepest"`)
- **Himmelblau** with **Newton Method** (`method = "newton"`)
- **Rosenbrock** with **Steepest Descent** (`method = "steepest"`)
- **Rosenbrock** with **Newton Method** (`method = "newton"`)

Default `Options` values in `main()`:
- `max_iter = 100000`
- `tol = 1e-4`
- `alpha0 = 1.0`
- `rho = 0.5`
- `c = 1e-4`

---

## Build and Run

### Prerequisites
- A C++11-compatible compiler (`g++` or `clang++`)

### Compilation
```bash
g++ -std=c++11 -O2 ls_backtracking.cpp -o ls_backtracking
