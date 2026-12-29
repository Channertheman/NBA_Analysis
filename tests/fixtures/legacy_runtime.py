import numpy as np
import pandas as pd
import cvxpy as cp
from numpy.linalg import pinv
from scipy.sparse import lil_matrix
from sklearn.linear_model import LogisticRegression

def solve_infinity_norm(
    y,
    X,
    D,
    project_grad_h=False,
    debug_infeasible=False,
    variable_names=None,
    infeasible_top_n=15,
):
    m = D.shape[0]

    # Step 1: Fit logistic regression with constant input
    try:
        X0 = X @ np.ones((X.shape[1], 1))
        # Keep the null score free of sklearn's default L2 penalty.
        clf = LogisticRegression(fit_intercept=False, solver='lbfgs', penalty=None)
        clf.fit(X0, y)
        beta0 = clf.coef_.flatten()
    except Exception as e:
        raise ValueError(f"Logistic regression failed: {e}")

    # Step 2: Compute predicted probabilities
    u0 = beta0[0] * np.ones(X.shape[1])
    p = 1 / (1 + np.exp(-X @ u0))
    p = np.clip(p, 1e-6, 1 - 1e-6)

    if np.any(np.isnan(p)) or np.any(np.isinf(p)):
        raise ValueError("Invalid probabilities p (NaN or Inf)")

    # Step 3: Compute gradient
    grad_h = X.T @ (y - p)

    if np.any(np.isnan(grad_h)) or np.any(np.isinf(grad_h)):
        raise ValueError("Invalid grad_h (NaN or Inf)")

    # Optional: project grad_h to column space of Dᵗ
    if project_grad_h:
        try:
            # Project directly onto the row space of D. Forming D @ D.T
            # squares its condition number and can retain numerical null modes,
            # producing an infeasible gradient with some BLAS/thread settings.
            P = pinv(D) @ D
            grad_h = grad_h.reshape(-1, 1)
            grad_h = (P @ grad_h).flatten()

        except Exception as e:
            raise ValueError(f"Projection failed: {e}")

    # Step 4: Solve the constrained optimization
    w = cp.Variable(m)
    constraints = [D.T @ w == grad_h]
    objective = cp.Minimize(cp.norm(w, "inf"))
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    # Step 5: Check solver status
    if prob.status != "optimal":
        if debug_infeasible:
            diagnostics = diagnose_infinity_norm_feasibility(
                y,
                X,
                D,
                variable_names=variable_names,
                top_n=infeasible_top_n,
            )
            print("Optimization infeasibility diagnostics")
            print(f"Status: {prob.status}")
            print(
                "grad_h distance from col(D.T): "
                f"L2={diagnostics['residual_l2']:.6g}, "
                f"Linf={diagnostics['residual_linf']:.6g}"
            )
            print(
                "rank(D.T)="
                f"{diagnostics['rank_D_transpose']} / "
                f"{diagnostics['n_variables']} variables"
            )
            print(diagnostics["top_variables"].to_string(index=False))
        raise ValueError(f"Optimization failed. Status: {prob.status}")

    return w.value, prob.value

def grid(df):
    grid_width = 20
    grid_height = 10
    num_bins = grid_width * grid_height

    # Step 1: Map each (x_bin, y_bin) to index
    bin_to_index = {(x, y): x * grid_height + y for x in range(grid_width) for y in range(grid_height)}

    # Step 2: Prepare possession-level feature matrix X and outcome vector y
    possessions = df['possession_number'].unique()
    n_possessions = len(possessions)
    X = lil_matrix((n_possessions, num_bins), dtype=np.float32)
    y = np.array([group['scored'].iloc[0] for _, group in df.groupby('possession_number')], dtype=np.int8)
    possession_to_index = {p: i for i, p in enumerate(possessions)}

    for pid, group in df.groupby('possession_number'):
        i = possession_to_index[pid]
        visited_bins = set(zip(group['x_bin'], group['y_bin']))
        for xb, yb in visited_bins:
            if (xb, yb) in bin_to_index:
                X[i, bin_to_index[(xb, yb)]] = 1
        y[i] = group['scored'].iloc[0]

    rows = []
    for xx in range(grid_width - 1):
        for yy in range(grid_height):
            i = xx * grid_height + yy
            row = np.zeros(num_bins)
            row[i] = -1
            row[i + grid_height] = 1
            rows.append(row)

    for xx in range(grid_width):
        for yy in range(grid_height - 1):
            i = xx * grid_height + yy
            row = np.zeros(num_bins)
            row[i] = -1
            row[i + 1] = 1
            rows.append(row)
    D_TV = np.vstack(rows)
    return X, y, D_TV
