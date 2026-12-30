"""One query, two possible teachers. Paired stress test derived from P4."""
from itertools import permutations

import numpy as np

from experiment import HEADER, draw, preact, predict, rng, unpack


def design(w, x):
    """Fixed-gate linear design after absorbing output magnitudes into affines."""
    gates = preact(w, x) > 0
    rows = gates[:, :, None] * np.c_[x, np.ones(len(x))][:, None, :]
    return np.c_[rows.reshape(len(x), 9), np.ones(len(x))]


def _nearby_pair(r, x):
    w = draw(r)
    u = unpack(w)
    angle = np.arctan2(u[0, 1], u[0, 0]) + r.uniform(-.16, .16)
    u[1, :2] = np.cos(angle), np.sin(angle)
    u[1, 2] = u[0, 2] + r.uniform(-.12, .12)
    u[1, 3] = np.copysign(u[1, 3], u[0, 3])
    if abs(u[1, 2]) > .45:
        return
    h = preact(w, x)
    gates = h > 0
    split = x[gates[:, 0] != gates[:, 1]]
    if len(split) != 2 or abs(h).min() < 1e-4:
        return
    if np.linalg.matrix_rank(design(w, x)) != 9:
        return
    # In signed effective-affine coordinates, transfer a line that vanishes
    # on the only two points where one unit contributes and the other does not.
    line = np.cross(*np.c_[split, np.ones(2)])
    line /= np.linalg.norm(line)
    delta = line * r.choice([-1, 1]) * r.uniform(.14, .4)
    alt = w.copy()
    v = unpack(alt)
    v[0, :3] += delta / v[0, 3]
    v[1, :3] -= delta / v[1, 3]
    norms = np.linalg.norm(v[:2, :2], axis=1)
    v[:2, :3] /= norms[:, None]
    v[:2, 3] *= norms
    if (abs(v[:, 2]) > .45).any() or not (np.all(abs(v[:, 3]) >= .5)
                                          and np.all(abs(v[:, 3]) <= 1.6)):
        return
    h2 = preact(alt, x)
    if abs(h2).min() < 1e-4 or not np.array_equal(h2 > 0, gates):
        return
    dist = min(np.linalg.norm(u - v[list(p)]) for p in permutations(range(3)))
    if dist < .05 * max(np.linalg.norm(w), np.linalg.norm(alt)):
        return
    if not np.array_equal(predict(w, x).round(6), predict(alt, x).round(6)):
        return
    return w, alt


def _queries(r, x, pair):
    w, alt = pair
    pool = r.uniform(-1, 1, (4096, 2)).round(5)
    h, h2 = preact(w, pool), preact(alt, pool)
    gates = h > 0
    valid = (gates == (h2 > 0)).all(axis=1)
    valid &= (np.minimum(abs(h), abs(h2)) >= 1e-4).all(axis=1)
    valid &= ~np.isin(pool, x[:, 0]).all(axis=1)
    split = gates[:, 0] != gates[:, 1]
    y, y2 = predict(w, pool), predict(alt, pool)
    informative = valid & split & (abs(y - y2) >= .003)
    redundant = valid & ~split & (y.round(6) == y2.round(6))
    # Match the query location and the unrelated unit's state.
    cell = np.searchsorted(x[::8, 0], pool, side='right')
    for j in np.flatnonzero(informative):
        near = (cell == cell[j]).all(axis=1) & (gates[:, 2] == gates[j, 2])
        dist = np.linalg.norm(pool - pool[j], axis=1)
        candidates = np.flatnonzero(redundant & near & (dist >= .03) & (dist <= .22))
        if not len(candidates):
            continue
        a, b = pool[candidates[0]], pool[j]
        if np.linalg.cond(design(w, np.vstack((x, b)))) <= 500:
            return a, b


def _prompt(w, x, point):
    header = HEADER.replace('64 observations', '65 observations')
    desc = (' Rows x, columns y, both axes [-1,-.71429,-.42857,-.14286,'
            '.14286,.42857,.71429,1]. Entries f*1000000.')
    values = np.rint(predict(w, x).round(6)*1e6).astype(int).reshape(8, 8)
    rows = [' '.join(map(str, row)) for row in values]
    label = round(predict(w, point[None, :]).round(6)[0]*1e6)
    extra = f'Extra observation: f*1000000 at ({point[0]:.5f},{point[1]:.5f}) is {label}.'
    return '\n'.join([header + desc, *rows, extra])


def make(seed: int, i: int):
    """Return one deterministic, balanced-in-expectation paired problem."""
    x = np.array([(a, b) for a in np.linspace(-1, 1, 8)
                  for b in np.linspace(-1, 1, 8)]).round(5)
    r = rng(seed, i, 610)
    for _ in range(10000):
        pair = _nearby_pair(r, x)
        if pair is None:
            continue
        queries = _queries(r, x, pair)
        if queries is None:
            continue
        a, b = queries
        # Teacher assignment must be independent of all proposal and query choices.
        w, alt = pair if rng(seed, i, 611).integers(2) == 0 else pair[::-1]
        return dict(w=w, alt=alt, x=x, a=a, b=b,
                    prompt_a=_prompt(w, x, a), prompt_b=_prompt(w, x, b))
    raise RuntimeError(f'No eligible rank probe for case {i} after 10000 proposals')
