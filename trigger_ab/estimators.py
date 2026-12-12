"""ATE estimators compared in the simulation. All take product-level arrays."""
import numpy as np


def naive_dim(y: np.ndarray, t: np.ndarray) -> float:
    """Difference in means."""
    return float(y[t == 1].mean() - y[t == 0].mean())


def cuped(y: np.ndarray, t: np.ndarray, x: np.ndarray) -> float:
    """CUPED: adjust outcome by pre-period covariate x, then difference in means."""
    theta = np.cov(y, x, ddof=0)[0, 1] / np.var(x)
    y_adj = y - theta * (x - x.mean())
    return naive_dim(y_adj, t)


def trigger_ols(y: np.ndarray, t: np.ndarray, r: np.ndarray) -> float:
    """Paper's model y = b0 + b1*r + b2*(T*r); ATE = b2 * mean(r).

    Works for full knowledge (true r) and partial knowledge (sampled r').
    """
    X = np.column_stack([np.ones_like(r), r, t * r])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[2] * r.mean())
