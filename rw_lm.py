"""Small-network Levenberg–Marquardt control with analytic derivatives.

The fitter uses observations only, with the same draw distribution as Adam.
For ReLU and leaky ReLU, polar coordinates avoid a continuous scale redundancy
without fixing any output signs. Convergence is local and can depend on starts.
"""
import numpy as np

from experiment import draw, unpack
from rw_metrics import HOMOGENEOUS, _activation, predict


def _encode(w, activation):
    """Use (angle, bias, coefficient) for positive homogeneous activations."""
    if activation not in HOMOGENEOUS:
        return w.copy()
    u = unpack(w)
    radius = np.hypot(u[:, 0], u[:, 1])
    theta = np.arctan2(u[:, 1], u[:, 0])
    return np.r_[np.c_[theta, u[:, 2]/radius, u[:, 3]*radius].ravel(), w[-1]]


def _decode(p, activation):
    if activation not in HOMOGENEOUS:
        return p.copy()
    theta, h, c = p[:-1].reshape(-1, 3).T
    return np.r_[np.c_[np.cos(theta), np.sin(theta), h, c].ravel(), p[-1]]


def _linearize(p, x, y, activation):
    """Residual and Jacobian at the current iterate in the fitted coordinates."""
    w = _decode(p, activation)
    u = unpack(w)
    z = x @ u[:, :2].T + u[:, 2]
    values, slopes = _activation(z, activation, grad=True)
    residual = values @ u[:, 3] + w[-1] - y
    dz = slopes * u[:, 3]
    if activation in HOMOGENEOUS:
        # d(cos(theta) x + sin(theta) y)/dtheta
        tangent = x[:, 1, None]*u[:, 0] - x[:, 0, None]*u[:, 1]
        blocks = np.stack((dz*tangent, dz, values), axis=2)
    else:
        blocks = np.stack((dz*x[:, 0, None], dz*x[:, 1, None], dz, values), axis=2)
    jac = np.column_stack((blocks.reshape(len(x), -1), np.ones(len(x))))
    return residual, jac


def _iterate(p, x, y, activation, steps):
    """Accept only descending steps, updating damping by actual/predicted gain."""
    residual, jac = _linearize(p, x, y, activation)
    objective = residual @ residual
    identity = np.eye(len(p))
    damping = .001 * np.max(np.sum(jac*jac, axis=0))
    growth = 2.
    for _ in range(steps):
        if objective <= 1e-28 or damping > 1e16:
            break
        # The augmented least-squares system avoids squaring the condition
        # number of J. The damping term keeps the system full column rank.
        A = np.vstack((jac, np.sqrt(damping)*identity))
        b = np.concatenate((-residual, np.zeros(len(p))))
        delta = np.linalg.lstsq(A, b, rcond=None)[0]
        if np.linalg.norm(delta) <= 1e-13 * (1 + np.linalg.norm(p)):
            break
        proposed = p + delta
        if np.max(np.abs(proposed)) <= 1e6:
            trial = predict(_decode(proposed, activation), x, activation) - y
            new = trial @ trial
            # At the damped solution, this equals ||r||² - ||r + J delta||².
            linear_step = jac @ delta
            expected = linear_step @ linear_step + 2*damping*(delta @ delta)
            if new < objective and expected > 0:
                gain = (objective - new) / expected
                p = proposed
                residual, jac = _linearize(p, x, y, activation)
                objective = new
                factor = max(1/3, 1 - (2*min(gain, 1.) - 1)**3)
                damping = max(1e-16, damping*factor)
                growth = 2.
                continue
        damping *= growth
        growth *= 2.
    return _decode(p, activation), objective


def fit(x, y, r, width, activation, starts=8, steps=150):
    """Return a flat vector selected solely by smallest observed squared error.

    Each start includes the initial draw and at most 'steps' attempts, including
    rejected steps. The only randomness is consumed by draw(r, width).
    """
    if min(starts, steps, width) < 1:
        raise ValueError("starts, steps and width must all be positive")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) == 0 or x.shape != (len(y), 2):
        raise ValueError("expected nonempty (n, 2) inputs and (n,) labels")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("observations must be finite")
    best = None
    loss = np.inf
    for _ in range(starts):
        init = _encode(draw(r, width), activation)
        candidate, objective = _iterate(init, x, y, activation, steps)
        if objective < loss:
            best, loss = candidate, objective
    if best is None:
        raise FloatingPointError("no finite training loss")
    return best
