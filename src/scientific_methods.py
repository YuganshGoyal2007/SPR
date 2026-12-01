"""Scientific computing demonstrations for experiments 1-6 and 9, 11."""
import time
import cProfile
import pstats
import io
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import root_scalar, curve_fit, minimize

def basic_calculations(a=12, b=5):
    return {
        "sum": a+b, "difference": a-b, "product": a*b,
        "quotient": a/b, "power": a**b, "sqrt_a": float(np.sqrt(a))
    }

def numpy_demo():
    a = np.array([10, 20, 30, 40])
    b = np.array([1, 2, 3, 4])
    return {"array": a, "vector_sum": a+b, "scaled": a*2,
            "mean": float(np.mean(a)), "shape": a.shape}

def matrix_demo():
    A = np.array([[4., 2.], [1., 3.]])
    B = np.array([[1., 0.], [2., 1.]])
    return {"A_plus_B": A+B, "A_dot_B": A@B, "transpose": A.T,
            "determinant": float(np.linalg.det(A)),
            "inverse": np.linalg.inv(A)}

def linear_algebra_demo():
    A = np.array([[3., 1.], [1., 2.]])
    b = np.array([9., 8.])
    vals, vecs = np.linalg.eig(A)
    return {"solution": np.linalg.solve(A, b),
            "eigenvalues": vals, "eigenvectors": vecs}

def root_and_integral_demo():
    root = root_scalar(lambda x: x*x-9, bracket=[0, 5], method="bisect").root
    integral, error = quad(lambda x: x*x, 0, 3)
    return {"root_of_x2_minus_9": float(root),
            "integral_x2_0_to_3": float(integral), "estimated_error": float(error)}

def interpolation_ode_demo():
    x = np.array([0., 1., 2., 3.])
    y = np.array([0., 2., 4., 6.])
    interpolator = interp1d(x, y, kind="linear")
    ode = solve_ivp(lambda t, z: 2*t, [0, 3], [0], t_eval=np.linspace(0, 3, 7))
    return {"interpolated_at_1_5": float(interpolator(1.5)),
            "ode_t": ode.t, "ode_y": ode.y[0]}

def fit_and_optimize_demo():
    x = np.arange(1., 6.)
    y = 2*x + 1
    def line(x, m, c):
        return m*x+c
    params, _ = curve_fit(line, x, y)
    opt = minimize(lambda z: (z[0]-3)**2 + 2, x0=[0.0])
    return {"slope_intercept": params, "minimum_x": float(opt.x[0]),
            "minimum_value": float(opt.fun)}

def profile_demo(n=200_000):
    values = list(range(n))
    t0 = time.perf_counter()
    list_result = [v*2 for v in values]
    list_seconds = time.perf_counter()-t0
    arr = np.arange(n)
    t0 = time.perf_counter()
    array_result = arr*2
    numpy_seconds = time.perf_counter()-t0
    return {"list_seconds": list_seconds, "numpy_seconds": numpy_seconds,
            "list_result_sample": list_result[:5],
            "numpy_result_sample": array_result[:5]}

def multiprocessing_square_sum(values):
    """Small pure-Python task used by app's multiprocessing demonstration."""
    return sum(x*x for x in values)
