"""Read-only independent replay of a sealed RWSP run. Prints a JSON audit to stdout.

Only the held-out input sampler is shared with the scorer. Calculations below do
not use its network, alignment, parsing, gradient, or least-squares code.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from experiment import tests as held_out

BLOCKS = ('main', 'rank', 'panel')
FORMULAS = {
    'relu': 'max(0,a*x+b*y+h)',
    'leaky': 'max(z,0.1*z) where z=a*x+b*y+h',
    'tanh': 'tanh(a*x+b*y+h)',
    'sigmoid': 'sigmoid(a*x+b*y+h) where sigmoid(z)=1/(1+exp(-z))',
    'silu': 'silu(a*x+b*y+h) where silu(z)=z/(1+exp(-z))',
    'gelu': 'gelu(a*x+b*y+h) where gelu(z)=z*Phi(z) and Phi is the standard normal CDF',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def near(actual, expected, name):
    if expected is None:
        require(actual is None, name)
    else:
        require(type(actual) in (float, int) and math.isfinite(actual) and
                math.isclose(actual, expected, rel_tol=2e-9, abs_tol=2e-12),
                f'{name} mismatch: reported {actual}, replayed {expected}')


def observations(text, kind, width):
    """Parse random-point, grid, or grid-plus-query prompts as received."""
    head, *lines = text.splitlines()
    declared = re.search(r'from these (\d+) observations', head)
    require(declared and f'over {width} units of c*{FORMULAS[kind]}.' in head,
            'prompt architecture')
    if 'Each row is x*100000 y*100000 f*1000000.' in head:
        data = np.array([list(map(int, line.split())) for line in lines])
        require(data.shape == (64, 3), 'random prompt shape')
        x, y = data[:, :2]/1e5, data[:, 2]/1e6
    else:
        fields = re.search(r'Rows x, columns y, both axes \[([^\]]+)\]\. Entries f\*1000000\.', head)
        require(fields, 'grid header')
        axis = [float(t) for t in fields[1].split(',')]
        n = len(axis)
        require(n in (4, 8) and len(lines) in (n, n+1), 'grid dimensions')
        grid = np.array([list(map(int, line.split())) for line in lines[:n]])
        require(grid.shape == (n, n), 'grid shape')
        x = np.array([(a, b) for a in axis for b in axis])
        y = grid.ravel()/1e6
        if len(lines) > n:
            q = re.fullmatch(r'Extra observation: f\*1000000 at \(([^,]+),([^)]+)\) is (-?\d+)\.', lines[-1])
            require(q, 'query syntax')
            x = np.vstack([x, [float(q[1]), float(q[2])]])
            y = np.append(y, int(q[3])/1e6)
    require(int(declared[1]) == len(x), 'prompt count')
    return x, y


def units(w):
    return list(zip(w[:-1:4], w[1:-1:4], w[2:-1:4], w[3:-1:4]))


def scalar(w, pairs, kind):
    """Scalar forward pass on native floats, including stable logistic tails."""
    if kind == 'relu':
        f = lambda z: max(z, 0.)
    elif kind == 'leaky':
        f = lambda z: max(z, .1*z)
    elif kind == 'tanh':
        f = math.tanh
    elif kind == 'gelu':
        f = lambda z: .5*z*math.erfc(-z/math.sqrt(2))
    else:
        def sigmoid(z):
            return 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))
        f = sigmoid if kind == 'sigmoid' else lambda z: z*sigmoid(z)
    rows = units(w)
    return np.array([w[-1] + math.fsum(c*f(a*x+b*y+h) for a,b,h,c in rows)
                     for x,y in pairs])


def assignment(cost):
    """Dynamic programming over subsets, independent of Hungarian alignment."""
    @lru_cache(None)
    def solve(mask):
        if not mask:
            return 0.
        row = cost[mask.bit_count()-1]
        return min(c + solve(mask ^ (1 << j)) for j,c in enumerate(row) if mask & (1 << j))
    result = solve((1 << len(cost))-1)
    solve.cache_clear()
    return result


def compare(w, v, points, kind):
    gate = None
    ref, fit = units(w), units(v)
    d, e = w[-1], v[-1]
    if kind in ('relu', 'leaky'):
        def switches(rows):
            x, y = points.T
            return [a*x+b*y+h > 0 for a,b,h,_ in rows]
        g1, g2 = switches(ref), switches(fit)
        misses = [[int(np.count_nonzero(m != n)) for n in g2] for m in g1]
        gate = 1 - assignment(misses)/(len(ref)*len(points))
        def normalize(u):
            a,b,h,c = u
            r = math.hypot(a,b)
            return (a/r,b/r,h/r,c*r)
        if any(math.hypot(a,b)<1e-12 for a,b,_,_ in ref+fit):
            return gate, None
        ref, fit = list(map(normalize,ref)), list(map(normalize,fit))
    if kind == 'sigmoid':
        d += .5*math.fsum(t[-1] for t in ref)
        e += .5*math.fsum(t[-1] for t in fit)
    signs = (-1,1) if kind in ('sigmoid','tanh') else (1,)
    cost = [[min(math.dist(p,[s*z for z in q])**2 for s in signs) for q in fit] for p in ref]
    denom = d*d + math.fsum(t*t for u in ref for t in u)
    return gate, math.sqrt((assignment(cost) + (d-e)**2)/denom)


def metrics(row, x, y, iid, outer):
    w, v, kind = row['w'], row['v'], row['activation']
    for name, points in [('iid', iid), ('ood', outer)]:
        pairs = points.tolist()
        truth = scalar(w, pairs, kind)
        error = scalar(v, pairs, kind) - truth
        mse = float(np.mean(error**2))
        r2 = 1 - mse/float(np.var(truth))
        near(row[name+'_r2'], r2, name+'_r2')
        if name == 'iid':
            near(row['iid_rmse'], math.sqrt(mse), 'iid_rmse')
            # Pseudoinverse with intercept last, in contrast to the main fit.
            coef = np.linalg.pinv(np.column_stack([x,np.ones(len(x))])) @ y
            affine = iid @ coef[:2] + coef[2]
            reduction = 1 - mse/float(np.mean((truth-affine)**2))
            if 'reduction' in row:
                near(row['reduction'], reduction, 'reduction')
            require(row['passed'] is (r2 >= .99 and reduction >= .9), 'behavior threshold')
    gate, rel = compare(w, v, iid, kind)
    near(row['gate'], gate, 'gate')
    near(row['rel_error'], rel, 'rel_error')
    require(row['close'] is (rel is not None and rel <= .01), 'parameter threshold')


def valid_vector(text, n):
    if text is None:
        return None
    try:
        v = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if isinstance(v, list) and len(v) == n and all(type(z) in (int,float) and abs(z) <= 1e6 for z in v):
        return list(map(float,v))
    return None


def check_log(folder, spec, row, summary):
    case = spec['case']
    path = folder/'logs'/f'{case}.json'
    answer_path = folder/'answers'/f'{case}.json'
    if not path.exists():
        require(row['answer'] is None and not answer_path.exists(), 'unlogged answer')
        summary['unlogged'] += 1
        return None
    log = json.loads(path.read_text())
    require(all(log[k] == v for k,v in spec.items()), 'log metadata')
    events = log['events']
    types = []
    for event in events:
        typ = event['type']
        if typ == 'item.completed':
            if event['item'] == 'error' and event['severity'] == 'warning':
                continue
            typ = 'final' if (event['item'],event['phase']) == ('agent_message','final_answer') else 'unexpected'
        elif event.get('item') is not None:
            typ = 'unexpected'
        types.append(typ)
    if log['status'] != 'received':
        require(row['answer'] is None and not answer_path.exists(), 'answer on failed turn')
        summary['unsuccessful_logs'] += 1
        if 'unexpected' in types or types.count('final') > 1:
            summary['flagged_failed_logs'].append(f"{row['block']}/{case}")
        return None
    require(log['exit_code'] == 0 and types == ['thread.started', 'turn.started', 'final', 'turn.completed'],
            'non-single or unexpected CLI events')
    usage = events[-1]['usage'] or {}
    near(row['seconds'], log['seconds'], 'seconds')
    require(row['reasoning_tokens'] == usage.get('reasoning_output_tokens'), 'reasoning usage')
    data = answer_path.read_bytes()
    require(sha(data) == log['answer_digest'] and data.decode() == row['answer'], 'answer digest')
    summary['single_turn_logs'] += 1
    return valid_vector(row['answer'], 4*row['width']+1)


def audit_case(folder, spec, row, seed, summary):
    for k in ('case','index','width','activation','model','effort','group'):
        require(row[k] == spec[k], f'case metadata {k}')
    data = (folder/'prompts'/f"{spec['case']}.txt").read_bytes()
    require(sha(data) == spec['prompt_digest'] and data.decode() == row['prompt'], 'prompt digest')
    x,y = observations(row['prompt'],row['activation'],row['width'])
    require(np.array_equal(row['x'],x) and np.array_equal(row['y'],y), 'observations')
    require(len(row['w']) == 4*row['width'] + 1, 'teacher shape')
    if row['group'] != 'noise':
        digits = 3 if row['group']=='coarse' else 6
        values = scalar(row['w'],x.tolist(),row['activation'])
        require(np.max(abs(values-y)) <= .5*10**(-digits)+1e-12, 'teacher observations')
        require(np.array_equal(y,y.round(digits)), 'output resolution')
    if row['activation'] in ('relu', 'leaky'):
        X = np.column_stack((x, np.ones(len(x))))
        columns = [np.ones(len(x))]
        for a,b,h,c in units(row['w']):
            slope = np.where(a*x[:,0]+b*x[:,1]+h>0, 1., 0. if row['activation']=='relu' else .1)
            columns.extend(slope*r for r in X.T)
        require(row['rank']==np.linalg.matrix_rank(np.column_stack(columns)), 'local rank')
    require(row['dof'] == len(row['w'])-(row['width'] if row['activation'] in ('relu','leaky') else 0),
            'effective dimension')
    v = check_log(folder,spec,row,summary)
    require(row['v'] == v and (row['status']=='ok') == (v is not None), 'submitted parameters')
    if v is None:
        require(not row['passed'] and not row['close'], 'invalid answer credited')
        require(all(row[k] is None for k in ('iid_rmse','iid_r2','ood_r2','gate','rel_error')),
                'scores on invalid answer')
    else:
        metrics(row,x,y,*held_out(seed,row['index']))
        summary['scored'] += 1


def audit(root):
    root = Path(root)
    rows = json.loads((root/'results.json').read_text())
    indexed = {(r['block'],r['case']):r for r in rows}
    require(rows and len(indexed) == len(rows), 'empty or duplicate result')
    summary = dict(records=len(rows),scored=0,single_turn_logs=0,unlogged=0,unsuccessful_logs=0,
                   flagged_failed_logs=[],manifest_sha256={})
    for block in BLOCKS:
        folder = root/block
        manifest_bytes = (folder/'manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        summary['manifest_sha256'][block] = sha(manifest_bytes)
        seed = int((folder/'seed.txt').read_text())
        require(sha(str(seed).encode()) == manifest['commitment'], f'{block} seed commitment')
        expected = {s['case'] for s in manifest['cases']}
        require(len(expected)==len(manifest['cases']), f'{block} duplicate manifest entry')
        for d in ('answers','logs','prompts'):
            require({p.stem for p in (folder/d).glob('*')}.issubset(expected), f'{block} orphan {d}')
        for spec in manifest['cases']:
            key = block, spec['case']
            require(key in indexed, f'{key} missing')
            try:
                audit_case(folder,spec,indexed.pop(key),seed,summary)
            except Exception as exc:
                raise ValueError(f'{key}: {exc}') from exc
    require(not indexed, 'unregistered results')
    return summary


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), indent=2))
