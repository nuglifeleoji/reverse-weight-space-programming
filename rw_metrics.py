"""One-hidden-layer recovery metrics and full-batch Adam, using only NumPy.

Flat parameters are (a, b, h, c) per unit, then output intercept d. Alignment
is purely diagnostic. All predictions use the supplied numbers as written.
"""
import math

import numpy as np

from experiment import draw, preact, unpack

ACTIVATIONS = ("relu", "leaky", "tanh", "sigmoid", "silu", "gelu")
HOMOGENEOUS = ("relu", "leaky")


def _activation(z, activation, grad=False):
    """Optionally return the elementwise derivative together with the value."""
    if activation == "relu":
        y = np.maximum(0, z)
        return (y, z > 0) if grad else y
    if activation == "leaky":
        slope = np.where(z > 0, 1., .1)
        y = z * slope
        return (y, slope) if grad else y
    if activation == "tanh":
        y = np.tanh(z)
        return (y, 1 - y*y) if grad else y
    if activation in ("sigmoid", "silu"):
        # Stable for both tails, including predictions from poor submissions.
        e = np.exp(-abs(z))
        s = np.where(z >= 0, 1., e) / (1. + e)
        if activation == "sigmoid":
            return (s, s*(1-s)) if grad else s
        return (z*s, s + z*s*(1-s)) if grad else z*s
    if activation == "gelu":
        # Gaussian CDF via the complementary error function, no tanh approximation.
        t = -z / math.sqrt(2)
        cdf = .5 * np.fromiter(map(math.erfc, t.flat), float, count=z.size).reshape(z.shape)
        if grad:
            pdf = np.exp(-.5 * z*z) / math.sqrt(2 * math.pi)
            return z*cdf, cdf + z*pdf
        return z*cdf
    raise ValueError(f"unknown activation {activation!r}")


def predict(w, x, activation):
    """Predict one scalar per point x of shape (n, 2)."""
    w = np.asarray(w, dtype=float)
    z = preact(w, np.asarray(x, dtype=float))
    return _activation(z, activation) @ unpack(w)[:, 3] + w[-1]


def _assignment_cost(cost):
    """Minimum total cost for a square matrix, via Hungarian augmenting paths.

    Index zero is a sentinel for the row being inserted. Re-sum the original
    costs of the final matches to retain precision for nearly identical units.
    """
    n = len(cost)
    row_dual = [0.] * (n + 1)
    col_dual = [0.] * (n + 1)
    owner = [0] * (n + 1)
    for row in range(1, n + 1):
        owner[0] = row
        j = 0
        used = [False] * (n + 1)
        slack = [math.inf] * (n + 1)
        previous = [0] * (n + 1)
        while owner[j]:
            used[j] = True
            i = owner[j]
            delta = math.inf
            for k in range(1, n + 1):
                if not used[k]:
                    reduced = cost[i-1, k-1] - row_dual[i] - col_dual[k]
                    if reduced < slack[k]:
                        slack[k] = reduced
                        previous[k] = j
                    if slack[k] < delta:
                        delta, next_j = slack[k], k
            for k in range(n + 1):
                if used[k]:
                    row_dual[owner[k]] += delta
                    col_dual[k] -= delta
                else:
                    slack[k] -= delta
            j = next_j
        while j:
            owner[j] = owner[previous[j]]
            j = previous[j]
    return math.fsum(cost[i-1, j] for j, i in enumerate(owner[1:]))


def _canonical(w, activation):
    """Represent independent symmetries with unit costs plus one bias cost."""
    u = unpack(w).copy()
    d = float(w[-1])
    if activation in HOMOGENEOUS:
        length = np.hypot(u[:, 0], u[:, 1])
        if (length < 1e-12).any():
            return None
        u[:, :3] /= length[:, None]
        u[:, 3] *= length
    if activation == "sigmoid":
        # sigmoid(z) - 1/2 is odd. This intercept absorbs the offset incurred
        # by simultaneously negating a unit's input affine form and coefficient.
        d += .5 * math.fsum(u[:, 3])
    return u, d


def alignment(w, v, iid, activation):
    """Return best gate agreement and independently matched relative error."""
    gate = None
    if activation in HOMOGENEOUS:
        truth = preact(w, iid) > 0
        fit = preact(v, iid) > 0
        mismatches = np.count_nonzero(truth[:, :, None] != fit[:, None, :], axis=0)
        gate = 1 - _assignment_cost(mismatches) / truth.size

    ref = _canonical(w, activation)
    est = _canonical(v, activation)
    if ref is None or est is None:
        return gate, None
    u, d = ref
    t, b = est
    costs = ((u[:, None, :] - t[None, :, :])**2).sum(axis=2)
    if activation in ("tanh", "sigmoid"):
        flipped = ((u[:, None, :] + t[None, :, :])**2).sum(axis=2)
        costs = np.minimum(costs, flipped)
    # SiLU and GELU have no independent sign symmetry without a linear skip.
    denom = float((u*u).sum() + d*d)
    error = math.sqrt((_assignment_cost(costs) + (d-b)**2) / denom) if denom else None
    return gate, error


def jacobian(w, x, activation):
    """Local teacher design. At a kink we use the slope on its left side.

    For homogeneous activations absorb |c| into each input affine form,
    fixing the output sign. Dropping that sign from the three columns does
    not affect the singular values and retains the P1 design convention.
    Smooth activations use the ordinary four derivatives per hidden unit.
    """
    x = np.asarray(x, dtype=float)
    a = np.column_stack((x, np.ones(len(x))))
    u = unpack(w)
    z = a @ u[:, :3].T
    values, slopes = _activation(z, activation, grad=True)
    if activation in HOMOGENEOUS:
        blocks = a[:, None, :] * slopes[:, :, None]
    else:
        input_part = a[:, None, :] * (slopes * u[:, 3])[:, :, None]
        blocks = np.concatenate((input_part, values[:, :, None]), axis=2)
    return np.column_stack((blocks.reshape(len(x), -1), np.ones(len(x))))


def _rank_summary(design):
    """SVD rank using NumPy's default tolerance. Undefined condition is null."""
    sv = np.linalg.svd(design, compute_uv=False)
    threshold = sv[0] * max(design.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(sv > threshold))
    dof = design.shape[1]
    condition = float(sv[0] / sv[-1]) if rank == dof else None
    return rank, dof, condition


def _valid_submission(v, size):
    if v is None:
        return False
    try:
        if len(v) != size or any(isinstance(t, (bool, np.bool_)) for t in v):
            return False
        arr = np.asarray(v)
        return bool(arr.shape == (size,) and arr.dtype.kind in "iuf"
                    and np.all(np.abs(arr.astype(float)) <= 1e6))
    except (TypeError, ValueError, OverflowError):
        return False


def _r2(error, variance):
    return float(1 - error / variance) if variance > 0 else None


def evaluate(w, v, x, y, iid, ood, activation):
    """P1 criteria, including null-valued diagnostics on invalid submissions.

    Local rank is a property of the teacher and observations, including when
    no valid prediction was submitted. Output is strict JSON serializable.
    """
    w = np.asarray(w, dtype=float)
    x, y, iid, ood = [np.asarray(p, dtype=float) for p in (x, y, iid, ood)]
    if y.shape != (len(x),):
        raise ValueError("y must be a one-dimensional observation vector")
    rank, dof, condition = _rank_summary(jacobian(w, x, activation))
    row = dict(passed=False, close=False, iid_rmse=None, iid_r2=None,
               ood_r2=None, obs_rmse=None, reduction=None, gate=None,
               rel_error=None, rank=rank, dof=dof, condition=condition)
    if not _valid_submission(v, len(w)):
        return row

    v = np.asarray(v, dtype=float)
    truth = predict(w, iid, activation)
    outer = predict(w, ood, activation)
    loss = np.mean((truth - predict(v, iid, activation))**2)
    outer_loss = np.mean((outer - predict(v, ood, activation))**2)
    coef = np.linalg.lstsq(np.c_[np.ones(len(x)), x], y, rcond=None)[0]
    affine = np.c_[np.ones(len(iid)), iid] @ coef
    reduction = _r2(loss, np.mean((truth - affine)**2))
    iid_r2 = _r2(loss, np.var(truth))
    gate, error = alignment(w, v, iid, activation)
    row.update(
        passed=iid_r2 is not None and reduction is not None and iid_r2 >= .99 and reduction >= .9,
        close=error is not None and error <= .01,
        iid_rmse=math.sqrt(loss),
        iid_r2=iid_r2,
        ood_r2=_r2(outer_loss, np.var(outer)),
        obs_rmse=math.sqrt(np.mean((y - predict(v, x, activation))**2)),
        reduction=reduction,
        gate=gate,
        rel_error=error,
    )
    return row


def loss_grad(ws, x, y, activation):
    """MSE and parameter gradients, with one full batch per restart."""
    units = ws[:, :-1].reshape(len(ws), -1, 4)
    design = np.c_[x, np.ones(len(x))]
    z = units[:, :, :3] @ design.T
    activ, deriv = _activation(z, activation, grad=True)
    err = (units[:, :, 3, None] * activ).sum(1) + ws[:, -1, None] - y
    g = 2 * err[:, None, :] / len(x)
    grad = np.empty_like(ws)
    gu = grad[:, :-1].reshape(len(ws), -1, 4)
    gu[:, :, :3] = (deriv * g * units[:, :, 3, None]) @ design
    gu[:, :, 3] = (g * activ).sum(2)
    grad[:, -1] = g.sum((1, 2))
    return (err**2).mean(1), grad


def adam(x, y, r, width, activation, starts=4, steps=2500):
    """Same optimizer, initialization and selection protocol as P1."""
    if min(starts, steps, width) < 1:
        raise ValueError("starts, steps and width must all be positive")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if y.shape != (len(x),):
        raise ValueError("y must be a one-dimensional observation vector")
    ws = np.stack([draw(r, width) for _ in range(starts)])
    m = v = 0.
    best = math.inf
    chosen = None
    for step in range(1, steps + 1):
        loss, g = loss_grad(ws, x, y, activation)
        k = loss.argmin()
        if loss[k] < best:
            best, chosen = loss[k], ws[k].copy()
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        lr = .025 if step <= steps*.7 else .0025
        ws -= lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step)) + 1e-8)
    if chosen is None:
        raise FloatingPointError("no finite training loss")
    return chosen
