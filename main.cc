#include <iostream>  // Include input-output stream library for printing results to the console
#include <cmath>     // Include mathematical library for operations like square root and powers
#include <vector>    // Include vector library for handling 2-element coordinate arrays
#include <string>    // Include string library for method option names

// Define a structure to encapsulate all method options and parameters matching the assignment specs
struct Options {
    std::string method;     // Search direction method selector: "steepest" or "newton"
    int max_iter;           // Maximum allowed number of optimization iterations (e.g., 100000)
    double tol;             // Convergence tolerance threshold for the gradient norm (e.g., 1e-4)
    double alpha0;          // Initial step length guess (bt_alpha = 1.0)
    double rho;             // Backtracking step length contraction factor (bt_rho = 0.5)
    double c;               // Armijo condition sufficient decrease parameter (bt_c = 1e-4)
};

// Function to evaluate the Himmelblau test function and its analytical derivatives with order control
void himmelblau(const std::vector<double>& x, int order, double& f, std::vector<double>& grad, std::vector<double>& hess_lower) {
    double x1 = x[0];       // Extract the first coordinate (x1) of the current position vector x
    double x2 = x[1];       // Extract the second coordinate (x2) of the current position vector x
    double u = x1 * x1 + x2 - 11.0; // Compute intermediate term u = x1^2 + x2 - 11
    double v = x1 + x2 * x2 - 7.0;  // Compute intermediate term v = x1 + x2^2 - 7

    f = u * u + v * v;      // Compute and store the scalar function value f(x)

    if (order >= 1) {       // Check if order is 1 or 2, meaning gradient evaluation is requested
        grad.resize(2);     // Resize the gradient vector to dimension 2
        grad[0] = 4.0 * x1 * u + 2.0 * v; // Compute analytical partial derivative with respect to x1
        grad[1] = 2.0 * u + 4.0 * x2 * v; // Compute analytical partial derivative with respect to x2
    }

    if (order == 2) {       // Check if order is 2, meaning Hessian matrix evaluation is requested
        hess_lower.resize(3); // Resize storage for lower triangular Hessian: [H11, H21, H22]
        hess_lower[0] = 4.0 * u + 8.0 * x1 * x1 + 2.0; // Compute and store H11 element
        hess_lower[1] = 4.0 * x1 + 4.0 * x2;           // Compute and store H21 (off-diagonal/lower) element
        hess_lower[2] = 2.0 + 4.0 * v + 8.0 * x2 * x2; // Compute and store H22 element
    }
}

// Function to evaluate the Rosenbrock test function and its analytical derivatives with order control
void rosenbrock(const std::vector<double>& x, int order, double& f, std::vector<double>& grad, std::vector<double>& hess_lower) {
    double x1 = x[0];       // Extract the first coordinate (x1) of the current position vector x
    double x2 = x[1];       // Extract the second coordinate (x2) of the current position vector x

    f = (1.0 - x1) * (1.0 - x1) + 100.0 * (x2 - x1 * x1) * (x2 - x1 * x1); // Compute scalar function value f(x)

    if (order >= 1) {       // Check if gradient evaluation is requested
        grad.resize(2);     // Resize gradient vector to dimension 2
        grad[0] = -2.0 * (1.0 - x1) - 400.0 * x1 * (x2 - x1 * x1); // Compute partial derivative wrt x1
        grad[1] = 200.0 * (x2 - x1 * x1);                          // Compute partial derivative wrt x2
    }

    if (order == 2) {       // Check if Hessian evaluation is requested
        hess_lower.resize(3); // Resize lower triangular Hessian storage vector
        hess_lower[0] = 2.0 - 400.0 * x2 + 1200.0 * x1 * x1; // Compute and store H11 element
        hess_lower[1] = -400.0 * x1;                         // Compute and store H21 element
        hess_lower[2] = 200.0;                               // Compute and store H22 element
    }
}

// Function to compute the steepest descent search direction
std::vector<double> steepest_descent(const std::vector<double>& grad) {
    std::vector<double> p(2); // Initialize search direction vector p of size 2
    p[0] = -grad[0];          // Set first component of p to the negative of gradient component 1
    p[1] = -grad[1];          // Set second component of p to the negative of gradient component 2
    return p;                 // Return the computed steepest descent direction vector
}

// Function to compute the Newton search direction for 2x2 matrices with positive definiteness check
std::vector<double> newton_direction(const std::vector<double>& grad, const std::vector<double>& hess_lower, bool& is_pd) {
    double H11 = hess_lower[0]; // Extract H11 element from lower triangular storage
    double H21 = hess_lower[1]; // Extract H21 (off-diagonal) element from storage
    double H22 = hess_lower[2]; // Extract H22 element from storage

    double det = H11 * H22 - H21 * H21; // Compute the determinant of the 2x2 Hessian matrix

    // Check if the Hessian matrix is symmetric positive definite (H11 > 0 and determinant > 0)
    if (H11 > 0.0 && det > 0.0) {
        is_pd = true;                   // Set positive definiteness flag to true
        std::vector<double> p(2);       // Initialize search direction vector p of size 2
        double inv_det = 1.0 / det;     // Compute reciprocal of the determinant for inverse calculation
        double inv_H11 = H22 * inv_det; // Compute (1,1) element of inverse Hessian matrix
        double inv_H12 = -H21 * inv_det;// Compute (1,2) element of inverse Hessian matrix
        double inv_H22 = H11 * inv_det; // Compute (2,2) element of inverse Hessian matrix

        p[0] = -(inv_H11 * grad[0] + inv_H12 * grad[1]); // Compute p1 = - (H^-1 * grad)_1
        p[1] = -(inv_H12 * grad[0] + inv_H22 * grad[1]); // Compute p2 = - (H^-1 * grad)_2
        return p;                       // Return the computed Newton direction vector
    } else {
        is_pd = false;                  // Set positive definiteness flag to false if matrix is indefinite/non-PD
        return steepest_descent(grad);  // Fall back to steepest descent direction as required by assignment
    }
}

// Function implementing the backtracking line search algorithm (Algorithm 3.1 in Nocedal/Wright)
template <typename Func>
double backtracking(const std::vector<double>& x, const std::vector<double>& p, Func f_eval, const Options& options) {
    double alpha = options.alpha0;      // Initialize step length alpha to initial alpha0 value
    double f_val;                       // Variable to store function value
    std::vector<double> dummy_g(2);     // Vector to store gradient for backtracking evaluation
    std::vector<double> dummy_h(3);     // Vector to store Hessian for backtracking evaluation
    
    f_eval(x, 1, f_val, dummy_g, dummy_h); // Evaluate function and gradient at current iterate x

    // Compute directional derivative: grad^T * p
    double dir_deriv = dummy_g[0] * p[0] + dummy_g[1] * p[1];

    std::vector<double> x_new(2);       // Vector to store candidate test point x + alpha * p
    double f_new;                       // Variable to store function value at candidate point

    // Loop to successively shrink step length until Armijo sufficient decrease condition is met
    while (true) {
        x_new[0] = x[0] + alpha * p[0]; // Compute candidate x1 coordinate
        x_new[1] = x[1] + alpha * p[1]; // Compute candidate x2 coordinate
        f_eval(x_new, 0, f_new, dummy_g, dummy_h); // Evaluate function value at the candidate point

        // Check Armijo condition: f(x + alpha*p) <= f(x) + c * alpha * grad^T * p
        if (f_new <= f_val + options.c * alpha * dir_deriv) {
            break;                      // Terminate backtracking loop if condition is satisfied
        }

        alpha *= options.rho;           // Multiply step length by contraction factor rho (backtracking)
        if (alpha < 1e-16) {            // Safety check to prevent infinite loops from numerical underflow
            break;                      // Terminate loop if step length becomes negligibly small
        }
    }
    return alpha;                       // Return the accepted step length alpha
}

// Main optimization function implementing line search framework with convergence and exit codes
template <typename Func>
void ls_backtracking(std::vector<double> x0, Func f_eval, const Options& options, std::vector<double>& x_opt, int& iter, int& exit_code) {
    std::vector<double> x = x0;         // Initialize current iterate vector x with starting point x0
    x_opt = x0;                         // Initialize optimal solution output holder
    double f_val;                       // Variable to store function value
    std::vector<double> grad(2);        // Vector to store gradient
    std::vector<double> hess_lower(3);  // Vector to store lower triangular Hessian

    for (int k = 0; k < options.max_iter; ++k) { // Main iteration loop running up to max_iter
        iter = k;                       // Record current iteration index in output parameter

        // Evaluate function, gradient, and Hessian at current point x (order = 2)
        f_eval(x, 2, f_val, grad, hess_lower);

        // Compute the Euclidean 2-norm of the gradient vector
        double grad_norm = std::sqrt(grad[0] * grad[0] + grad[1] * grad[1]);

        // Check termination condition (b): norm of gradient <= tolerance (Exit code 0)
        if (grad_norm <= options.tol) {
            exit_code = 0;              // Set exit code to 0 indicating successful convergence
            x_opt = x;                  // Assign current iterate as the optimal solution found
            return;                     // Exit optimization routine
        }

        std::vector<double> p(2);       // Vector to store search direction p_k
        if (options.method == "steepest") {
            p = steepest_descent(grad); // Compute steepest descent direction if method is steepest
        } else if (options.method == "newton") {
            bool is_pd = false;         // Boolean flag to track Hessian positive definiteness
            p = newton_direction(grad, hess_lower, is_pd); // Compute Newton direction with PD check
        } else {
            p = steepest_descent(grad); // Unknown method name: default to steepest descent
        }

        // Check if computed search direction is a valid descent direction (grad^T * p < 0)
        double desc_check = grad[0] * p[0] + grad[1] * p[1];
        if (desc_check >= 0.0) {
            exit_code = 2;              // Set exit code to 2 indicating search direction is not a descent direction
            x_opt = x;                  // Assign current point as result
            return;                     // Exit optimization routine
        }

        // Compute optimal step length alpha using backtracking line search
        double alpha = backtracking(x, p, f_eval, options);

        // Update current iterate: x_{k+1} = x_k + alpha * p_k
        x[0] = x[0] + alpha * p[0];     // Update first coordinate of iterate x
        x[1] = x[1] + alpha * p[1];     // Update second coordinate of iterate x
    }

    // Check termination condition (c): maximum number of iterations exceeded (Exit code 1)
    iter = options.max_iter;            // All max_iter iterations were performed
    exit_code = 1;                      // Set exit code to 1 indicating iteration limit exceeded
    x_opt = x;                          // Assign final iterate as result
}

// Main entry point replicating all starting points and test calls from ls_test.m
int main() {
    Options options;                    // Instantiate Options structure object
    options.max_iter = 100000;          // Set max iterations matching ls_options.m (1e5)
    options.tol = 1e-4;                 // Set convergence tolerance matching ls_options.m (1e-4)
    options.alpha0 = 1.0;               // Set initial step length (bt_alpha = 1)
    options.rho = 0.5;                  // Set backtracking contraction factor (bt_rho = 0.5)
    options.c = 1e-4;                   // Set Armijo constant (bt_c)

    // Define all 7 starting points from ls_test.m
    std::vector<std::vector<double>> start_points = {
        {-0.270845, -0.923039}, // initx0
        {3.0, -1.0},             // initx1
        {4.0, 2.0},              // initx2
        {0.0, 0.0},              // initx3
        {2.0, 3.0},              // initx4
        {10.0, 20.0},            // initx5
        {-50.0, 120.0}           // initx6
    };

    std::vector<double> x_opt(2);       // Declare vector for optimal solution
    int iter = 0;                       // Declare iteration counter
    int exit_code = 0;                  // Declare exit code variable

    // --- TEST 1: Himmelblau with Steepest Descent ---
    options.method = "steepest";
    std::cout << "=== Himmelblau (Steepest Descent) ===" << std::endl;
    for (size_t i = 0; i < start_points.size(); ++i) {
        ls_backtracking(start_points[i], himmelblau, options, x_opt, iter, exit_code);
        std::cout << "Start " << i << " -> Opt x: [" << x_opt[0] << ", " << x_opt[1] 
                  << "] | Iterations: " << iter << " | Exit Code: " << exit_code << std::endl;
    }

    // --- TEST 2: Himmelblau with Newton Method ---
    options.method = "newton";
    std::cout << "\n=== Himmelblau (Newton Method) ===" << std::endl;
    for (size_t i = 0; i < start_points.size(); ++i) {
        ls_backtracking(start_points[i], himmelblau, options, x_opt, iter, exit_code);
        std::cout << "Start " << i << " -> Opt x: [" << x_opt[0] << ", " << x_opt[1] 
                  << "] | Iterations: " << iter << " | Exit Code: " << exit_code << std::endl;
    }

    // --- TEST 3: Rosenbrock with Steepest Descent ---
    options.method = "steepest";
    std::cout << "\n=== Rosenbrock (Steepest Descent) ===" << std::endl;
    for (size_t i = 0; i < start_points.size(); ++i) {
        ls_backtracking(start_points[i], rosenbrock, options, x_opt, iter, exit_code);
        std::cout << "Start " << i << " -> Opt x: [" << x_opt[0] << ", " << x_opt[1] 
                  << "] | Iterations: " << iter << " | Exit Code: " << exit_code << std::endl;
    }

    // --- TEST 4: Rosenbrock with Newton Method ---
    options.method = "newton";
    std::cout << "\n=== Rosenbrock (Newton Method) ===" << std::endl;
    for (size_t i = 0; i < start_points.size(); ++i) {
        ls_backtracking(start_points[i], rosenbrock, options, x_opt, iter, exit_code);
        std::cout << "Start " << i << " -> Opt x: [" << x_opt[0] << ", " << x_opt[1] 
                  << "] | Iterations: " << iter << " | Exit Code: " << exit_code << std::endl;
    }

    return 0;                           // Return 0 indicating successful execution completion
}