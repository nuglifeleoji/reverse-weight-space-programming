"""Score once, without refitting submitted answers. Only NumPy is needed."""
import csv
from itertools import permutations
import json
from pathlib import Path
import sys
import numpy as np
import geometry
from experiment import (draw, observations, preact, predict, rng, tests, unpack, verify)

def parse(path,width=3):
    if not path.exists():
        return None, "missing"
    try:
        v = json.loads(path.read_text())
        if not isinstance(v, list) or len(v) != 4*width+1:
            return None, "shape"
        if not all(type(a) in (float,int) and abs(a) <= 1e6 for a in v):
            return None, "number"
        return np.array(v, dtype=float), "ok"
    except (ValueError, RecursionError):
        return None, "syntax"

def canonical(w):
    u = unpack(w).copy()
    norm = np.hypot(u[:,0], u[:,1])
    if (norm < 1e-12).any():
        return None  # constant units have no unit normal
    u[:,:3] /= norm[:,None]
    u[:,3] *= norm
    return u

def alignment(target, w, x):
    ref, fit = canonical(target), canonical(w)
    ref_gate, gate = preact(target,x)>0, preact(w,x)>0
    pairs = list(permutations(range(len(ref))))
    rates = np.mean(ref_gate[:,:,None] == gate[:,None,:],axis=0)
    agreement = max(rates[np.arange(len(ref)),p].mean() for p in pairs)
    if fit is None:
        return agreement, None
    scale = np.linalg.norm(np.r_[ref.ravel(),target[-1]])
    error = min(np.linalg.norm(np.r_[(ref-fit[list(p)]).ravel(),target[-1]-w[-1]])
                for p in pairs) / scale
    return agreement, error

def features(x, degree):
    m = np.c_[np.ones(len(x)), x]
    if degree==1:
        return m
    return np.c_[m, x**2, x[:,0]*x[:,1]]

def least_squares(x,y,degree):
    coef = np.linalg.lstsq(features(x,degree),y,rcond=None)[0]
    return lambda z: features(z,degree) @ coef

def nearest(x,y,z):
    return y[np.argmin(np.sum((z[:,None]-x)**2,axis=2),axis=1)]

def loss_grad(ws,x,y):
    # Batch over restarts. One scalar output per example per start.
    u = ws[:,:-1].reshape(len(ws),-1,4)
    a = np.c_[x,np.ones(len(x))]
    h = u[:,:,:3] @ a.T
    activ = np.maximum(0,h)
    err = (u[:,:,3,None]*activ).sum(1)+ws[:,-1,None]-y
    g = 2*err[:,None,:]/len(x)
    grad = np.empty_like(ws)
    gu = grad[:,:-1].reshape(len(ws),-1,4)
    gu[:,:,:3] = ((h>0)*g*u[:,:,3,None]) @ a
    gu[:,:,3] = (g*activ).sum(2)
    grad[:,-1] = g.sum((1,2))
    return (err**2).mean(1),grad

def adam(x,y,r,steps=2500,width=3,starts=4):
    ws = np.stack([draw(r,width) for _ in range(starts)])
    m = v = 0.
    best = np.inf
    for step in range(1,steps+1):
        loss,g = loss_grad(ws,x,y)
        k = loss.argmin()
        if loss[k]<best:
            best, chosen = loss[k],ws[k].copy()
        m = .9*m+.1*g
        v = .999*v+.001*g*g
        lr = .025 if step<=steps*.7 else .0025
        ws -= lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return chosen

def wilson(passes,n):
    z = 1.95996398454
    center = (passes+.5*z*z)/(n+z*z)
    half = z*np.sqrt(passes*(1-passes/n)+.25*z*z)/(n+z*z)
    return max(0,center-half),min(1,center+half)

def mse(a,b):
    return np.mean((a-b)**2)

def score_case(seed,i,arm,answer,shifted,width=3):
    x,y = observations(seed,i,arm,width)
    target = draw(rng(seed,i,0),width)
    iid,ood = tests(seed,i)
    truth,outer = predict(target,iid),predict(target,ood)
    affine = least_squares(x,y,1)
    ref = mse(truth,affine(iid))
    trained = adam(x,y,rng(seed,i,4),width=width)
    records = []
    def evaluate(name,w=None,fn=None,status='ok'):
        rec = dict(case=f'{arm}{i:02d}',method=name,status=status,passed=False,
                   obs_rmse=None,iid_rmse=None,iid_r2=None,ood_r2=None,
                   reduction=None,gate=None,rel_error=None,close=False)
        records.append(rec)
        if status!='ok':
            return
        if w is not None:
            fn = lambda z: predict(w,z)
            rec['gate'],rec['rel_error'] = alignment(target,w,iid)
            rec['close'] = bool(rec['rel_error'] is not None and rec['rel_error']<=.01)
        err = mse(truth,fn(iid))
        rec.update(obs_rmse=np.sqrt(mse(y,fn(x))),iid_rmse=np.sqrt(err),
                   iid_r2=1-err/np.var(truth),ood_r2=1-mse(outer,fn(ood))/np.var(outer),
                   reduction=1-err/ref)
        rec['passed'] = bool(rec['iid_r2']>=.99 and rec['reduction']>=.9)
    evaluate('model',answer[0],status=answer[1])
    evaluate('affine',fn=affine)
    evaluate('quadratic',fn=least_squares(x,y,2))
    evaluate('nearest',fn=lambda z:nearest(x,y,z))
    evaluate('random',draw(rng(seed,i,5),width))
    evaluate('shifted',shifted[0],status=shifted[1])
    evaluate('adam',trained)
    if width!=3:
        return records,dict(target=target.tolist(),adam=trained.tolist())
    geometric,patches = geometry.solve(x,y)
    evaluate('geometry*',geometric,status='ok' if geometric is not None else 'few planes')
    return records,dict(target=target.tolist(),adam=trained.tolist(),patches=patches,
                        geometry=None if geometric is None else geometric.tolist())

def fmt(value):
    if value is None:
        return '—'
    if .99999 < value < 1:
        return f'1 − {1-value:.3g}'
    return f'{value:.7g}'

def report(rows,n):
    lines = ['# Replay','', 'Medians use valid outputs only. Counts include failures. Intervals assume independent teachers.','',
             '|Arm|Method|Valid|Pass|95% Wilson|Median test R²|Median outer R²|Median gate|Median relative error|Close|',
             '|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for arm in dict.fromkeys(r['case'][0] for r in rows):
        for name in dict.fromkeys(r['method'] for r in rows):
            group = [r for r in rows if r['case'][0]==arm and r['method']==name]
            k = sum(r['passed'] for r in group)
            lo,hi = wilson(k,n)
            def median(col):
                vals = [r[col] for r in group if r[col] is not None]
                return fmt(np.median(vals)) if vals else '—'
            valid = sum(r['status']=='ok' for r in group)
            close = sum(r['close'] for r in group) if median('gate')!='—' else '—'
            lines.append(f"|{arm}|{name}|{valid}|{k}/{n}|{lo:.1%}–{hi:.1%}|"
                         f"{median('iid_r2')}|{median('ood_r2')}|{median('gate')}|{median('rel_error')}|{close}|")
    if any(r['method']=='geometry*' for r in rows):
        lines += ['', 'Geometry is an exploratory baseline added after some answers arrived, before scoring.']
    lines += ['', '## Every model output','',
              '|Case|Pass|Test RMSE|Test R²|Outer R²|MSE reduction vs affine|Gate|Relative error|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['method']=='model':
            fields = ('iid_rmse','iid_r2','ood_r2','reduction','gate','rel_error')
            vals = '|'.join(fmt(r[k]) for k in fields)
            lines.append(f"|{r['case']}|{r['passed']}|{vals}|")
    return '\n'.join(lines)+'\n'

def replay(folder):
    seed,n = verify(folder)
    if n<2:
        raise ValueError('cyclic control needs at least two teachers')
    rows,weights = [],{}
    config = json.loads((folder/'manifest.json').read_text())
    width = config.get('width',3)
    for arm in config.get('arms','RG'):
        answers = [parse(folder/'answers'/f'{arm}{i:02d}.json',width) for i in range(1,n+1)]
        for i,ans in enumerate(answers,1):
            records,ws = score_case(seed,i,arm,ans,answers[i%n],width)
            rows.extend(records)
            weights[f'{arm}{i:02d}'] = ws
    with (folder/'scores.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (folder/'weights.json').write_text(json.dumps(weights,indent=2)+'\n')
    summary = report(rows,n)
    (folder/'summary.md').write_text(summary)
    print(summary)

if __name__=='__main__':
    replay(Path(sys.argv[1]))
