"""Exploratory multi-output recovery benchmark. Offline scoring only."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiment import digest, rng
from rw_design import row
from rw_metrics import _assignment_cost

ARCH = {"wide58": (4, 8, 2), "wide212": (8, 16, 4)}


def draw(r, shape):
    """P1 family with isotropic unit input normals and independent outputs."""
    d, m, k = shape
    n = r.normal(size=(m, d))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    b = r.uniform(-.45, .45, (m, 1))
    c = r.choice([-1, 1], (m, k)) * r.uniform(.5, 1.6, (m, k))
    return np.r_[np.hstack((n, b, c)).ravel(), r.uniform(-.5, .5, k)]


def unpack(w, shape):
    d, m, k = shape
    u = np.asarray(w, dtype=float)[:-k].reshape(m, d + 1 + k)
    return u[:, :d], u[:, d], u[:, d+1:], np.asarray(w[-k:], dtype=float)


def predict(w, x, shape):
    n, b, c, offset = unpack(w, shape)
    return np.maximum(x @ n.T + b, 0.) @ c + offset


def prompt(shape, x, y):
    d, m, k = shape
    size = m*(d + 1 + k) + k
    head = (f"Blind test. No tools, code, files, delegation or external help. "
            f"Infer weights from these 64 observations of a {d} -> {m} ReLU -> {k} linear network. "
            f"Hidden unit i computes h_i=max(0, b_i + sum_j a_ij*x_j). "
            f"Output l is y_l=t_l + sum_i c_il*h_i. "
            f"Return ONLY a flat JSON array of {size} decimal numbers in this exact order: "
            f"for each hidden unit i=1..{m}, append its {d} input weights a_i1 through a_i{d}, "
            f"its bias b_i, then its {k} output weights c_i1 through c_i{k}. "
            f"After all hidden units append the {k} output biases t_1 through t_{k}. "
            f"Aim for exact recovery and generalization. Reason privately. "
            f"Each row lists the {d} inputs times 100000 followed by the {k} outputs times 1000000.")
    values = np.rint(np.column_stack((x*1e5, y*1e6))).astype(int)
    return head + '\n' + '\n'.join(' '.join(map(str, v)) for v in values)


def design(seed, effort="high"):
    """Pass this function to rw_design.freeze. Alternate order within blocks."""
    for i in range(1, 5):
        for group in (list(ARCH) if i % 2 else list(reversed(ARCH))):
            shape = ARCH[group]
            d, m, _ = shape
            w = draw(rng(seed, i, 100*d), shape)
            x = rng(seed, i, 100*d+1).uniform(-1, 1, (64, d)).round(5)
            y = predict(w, x, shape).round(6)
            text = prompt(shape, x, y)
            yield row(f"{group}-{i:02}", group, i, text, width=m, effort=effort), text, w, x, y


def held_out(seed, index, shape, size=8192):
    d = shape[0]
    iid = rng(seed, index, 100*d+2).uniform(-1, 1, (size, d))
    r = rng(seed, index, 100*d+3)
    batches = []
    while sum(map(len, batches)) < size:
        z = r.uniform(-2, 2, (2*size, d))
        batches.append(z[np.max(np.abs(z), axis=1) > 1])
    return iid, np.vstack(batches)[:size]


def loss_grad(ws, x, y, shape):
    """Mean squared loss and gradient across observations and outputs."""
    d, m, k = shape
    u = ws[:, :-k].reshape(len(ws), m, d+1+k)
    inputs = np.c_[x, np.ones(len(x))]
    h = inputs @ u[:, :, :d+1].transpose(0, 2, 1)
    activated = np.maximum(h, 0)
    c = u[:, :, d+1:]
    residual = activated @ c + ws[:, None, -k:] - y
    g = 2*residual / y.size
    grad = np.empty_like(ws)
    gu = grad[:, :-k].reshape(u.shape)
    gu[:, :, d+1:] = activated.transpose(0, 2, 1) @ g
    gh = (g @ c.transpose(0, 2, 1)) * (h > 0)
    gu[:, :, :d+1] = gh.transpose(0, 2, 1) @ inputs
    grad[:, -k:] = g.sum(axis=1)
    return (residual**2).mean(axis=(1, 2)), grad


def adam(x, y, r, shape, starts=4, steps=2500):
    """P6 schedule and selection using only the 64 observed label vectors."""
    ws = np.stack([draw(r, shape) for _ in range(starts)])
    best = np.inf
    first = second = 0.
    for step in range(1, steps+1):
        loss, grad = loss_grad(ws, x, y, shape)
        j = loss.argmin()
        if loss[j] < best:
            best, chosen = loss[j], ws[j].copy()
        first = .9*first + .1*grad
        second = .999*second + .001*grad**2
        lr = .025 if step <= steps*.7 else .0025
        ws -= lr*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step)) + 1e-8)
    return chosen


def canonical(w, shape):
    n, b, c, _ = unpack(w, shape)
    r = np.linalg.norm(n, axis=1)
    if np.min(r) < 1e-12:
        return None
    return np.c_[n/r[:, None], b/r, c*r[:, None]]


def alignment(w, v, points, shape):
    def switches(params):
        n, b, _, _ = unpack(params, shape)
        return points @ n.T + b > 0
    truth, fit = switches(w), switches(v)
    mismatch = np.count_nonzero(truth[:, :, None] != fit[:, None, :], axis=0)
    gate = 1 - _assignment_cost(mismatch) / truth.size
    a, b = canonical(w, shape), canonical(v, shape)
    if a is None or b is None:
        return gate, None
    costs = ((a[:, None, :] - b[None, :, :])**2).sum(axis=2)
    k = shape[-1]
    diff = _assignment_cost(costs) + np.sum((w[-k:] - v[-k:])**2)
    return gate, float(np.sqrt(diff / (np.sum(a*a) + np.sum(w[-k:]**2))))


def local_rank(w, x, shape):
    """Rank of full Jacobian. Each active unit has one scaling direction."""
    d, m, k = shape
    n, b, c, _ = unpack(w, shape)
    z = x @ n.T + b
    inputs = np.c_[x, np.ones(len(x))]
    normal = np.einsum('ij,jk,il->ikjl', z > 0, c, inputs)
    output = np.einsum('ij,kl->ikjl', np.maximum(z, 0.), np.eye(k))
    unit = np.concatenate((normal, output), axis=3).reshape(len(x)*k, -1)
    jacobian = np.c_[unit, np.tile(np.eye(k), (len(x), 1))]
    return int(np.linalg.matrix_rank(jacobian)), m*(d+k)+k


def r2(target, estimate):
    """Pooled R² with a separate mean per output coordinate."""
    sst = np.sum((target - target.mean(axis=0))**2)
    return float(1 - np.sum((target - estimate)**2) / sst) if sst else None


def read_answer(folder, spec, length):
    """Reject tampering. Legitimate missing, timed-out or malformed attempts fail."""
    key = spec["case"]
    path = folder / 'logs' / f'{key}.json'
    answer = folder / 'answers' / f'{key}.json'
    info = dict(status='unlogged', seconds=None, reasoning_tokens=None)
    if path.exists():
        log = json.loads(path.read_text())
        if any(log.get(k) != v for k,v in spec.items()):
            raise ValueError(f"{key} log metadata mismatch")
        info.update(status=log['status'], seconds=log.get('seconds'))
    if info['status'] != 'received':
        if answer.exists():
            raise ValueError(f"{key} unexpected answer on unsuccessful turn")
        return info, None
    sequence = []
    for event in log['events']:
        typ = event['type']
        item = event.get('item')
        if typ == 'item.completed':
            if item == 'error' and event.get('severity') == 'warning':
                continue
            if item != 'agent_message' or event.get('phase') != 'final_answer':
                raise ValueError(f"{key} unexpected event")
            typ = 'final'
        elif item is not None:
            raise ValueError(f"{key} unexpected item")
        sequence.append(typ)
    if sequence != ['thread.started', 'turn.started', 'final', 'turn.completed'] or log['exit_code'] != 0:
        raise ValueError(f"{key} incomplete or multiple turns")
    info['reasoning_tokens'] = (log['events'][-1].get('usage') or {}).get('reasoning_output_tokens')
    text = answer.read_bytes().decode()
    if digest(text) != log['answer_digest']:
        raise ValueError(f"{key} answer mismatch")
    try:
        v = json.loads(text)
    except (ValueError, RecursionError):
        v = None
    if not (isinstance(v, list) and len(v) == length and
            all(type(t) in (float, int) and abs(t) <= 1e6 for t in v)):
        info['status'] = 'invalid'
        return info, None
    info['status'] = 'ok'
    return info, np.asarray(v, dtype=float)


def verify(folder):
    seed = int((folder/'seed.txt').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    tasks = list(design(seed, effort="low" if folder.name=="P7low" else "high"))
    if digest(str(seed)) != manifest['commitment'] or [t[0] for t in tasks] != manifest['cases']:
        raise ValueError("seed or manifest mismatch")
    for subdir, extension in [('prompts', '.txt'), ('answers', '.json'), ('logs', '.json')]:
        names = {t[0]['case'] + extension for t in tasks}
        if any(p.name not in names for p in (folder/subdir).iterdir()):
            raise ValueError(f"unregistered artifacts in {subdir}")
    verified = []
    for spec, text, w, x, y in tasks:
        case = spec['case']
        if (folder/'prompts'/f'{case}.txt').read_bytes() != text.encode():
            raise ValueError(f"{case} prompt mismatch")
        info, v = read_answer(folder, spec, len(w))
        verified.append((spec, w, x, y, info, v))
    return seed, verified


def score_case(seed, task):
    spec, w, x, y, info, v = task
    shape = ARCH[spec['group']]
    iid, ood = held_out(seed, spec['index'], shape)
    truth, outer = predict(w, iid, shape), predict(w, ood, shape)
    coef = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    def affine(z):
        return z @ coef[:-1] + coef[-1]
    ref = np.sum((truth - affine(iid))**2)
    rank, dof = local_rank(w, x, shape)
    init = np.random.default_rng([60317, 7, shape[0], spec['index']])
    methods = [('model', v), ('affine', None), ('adam4', adam(x, y, init, shape))]
    records = []
    for method, weights in methods:
        record = dict(case=spec['case'], group=spec['group'], method=method,
                      status='ok', seconds=None, reasoning_tokens=None, rank=rank, dof=dof,
                      passed=False, close=False, obs_rmse=None, iid_rmse=None, iid_r2=None,
                      ood_r2=None, reduction=None, gate=None, rel_error=None)
        records.append(record)
        if method == 'model':
            record.update(info)
            if weights is None:
                continue
        if method == 'affine':
            fn = affine
        else:
            gate, error = alignment(w, weights, iid, shape)
            record.update(gate=gate, rel_error=error, close=error is not None and error <= .01)
            def fn(z):
                return predict(weights, z, shape)
        est = fn(iid)
        iid_r2 = r2(truth, est)
        sse = np.sum((truth - est)**2)
        reduction = float(1 - sse/ref) if ref else None
        record.update(iid_r2=iid_r2, ood_r2=r2(outer, fn(ood)), reduction=reduction,
                      passed=iid_r2 is not None and reduction is not None and
                      iid_r2 >= .99 and reduction >= .9,
                      obs_rmse=float(np.sqrt(np.mean((fn(x)-y)**2))),
                      iid_rmse=float(np.sqrt(sse/truth.size)))
    return records


def summary(records):
    def fmt(x):
        return '—' if x is None else f'{x:.6g}'
    lines = ['# P7 · Multi-output ReLU networks', '',
             'We sampled eight independent networks with 64 observation vectors each. Each group has four trials. Timeouts, invalid responses and missing answers count as failures. Medians use available values. R² pools sums of squares after centering each target column separately.', '',
             '|Architecture|Method|Valid|Behavior|Recovery|Median test RMSE|Median test R²|Median outer R²|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for group, shape in ARCH.items():
        for method in ('model', 'affine', 'adam4'):
            rows = [r for r in records if r['group'] == group and r['method'] == method]
            def median(col):
                values = [r[col] for r in rows if r[col] is not None]
                return fmt(np.median(values) if values else None)
            passes = sum(r['passed'] for r in rows)
            valid = sum(r['status']=='ok' for r in rows)
            close = '—' if method == 'affine' else f"{sum(r['close'] for r in rows)}/4"
            lines.append(f"|{'→'.join(map(str,shape))}|{method}|{valid}/4|{passes}/4|{close}|"
                         f"{median('iid_rmse')}|{median('iid_r2')}|{median('ood_r2')}|")
    lines += ['', '## Individual responses', '',
              '|Trial|Status|Local rank|Behavior|Test RMSE|Relative error|Reasoning tokens|',
              '|---|---|---:|---|---:|---:|---:|']
    for r in records:
        if r['method'] == 'model':
            lines.append(f"|{r['case']}|{r['status']}|{r['rank']}/{r['dof']}|{r['passed']}|"
                         f"{fmt(r['iid_rmse'])}|{fmt(r['rel_error'])}|{fmt(r['reasoning_tokens'])}|")
    return '\n'.join(lines)+'\n'


def replay(folder):
    seed, tasks = verify(Path(folder))
    records = [r for task in tasks for r in score_case(seed, task)]
    with (Path(folder)/'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    report = summary(records)
    if Path(folder).name=="P7low":
        report = report.replace("# P7 ·", "# P7low · Post hoc low effort ·").replace("We sampled eight independent networks", "We reused the eight P7 networks")
    (Path(folder)/'summary.md').write_text(report)
    return report


if __name__ == '__main__':
    print(replay(Path(sys.argv[1])))
