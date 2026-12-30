"""Exploratory analyses of P2 and P3. Never replaces a scored submission."""
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from experiment import observations, preact, predict, tests, unpack, verify
from score import alignment, canonical, mse

def witness(folder):
    seed,_ = verify(folder)
    w = np.array(json.loads((folder/'weights.json').read_text())['G02']['target'])
    x,y = observations(seed,2,'G',6)
    gates = preact(w,x)>0
    disagree = x[gates[:,0]!=gates[:,4]]
    assert len(disagree)==2
    # Transfer an affine function vanishing on both split decisions.
    line = np.cross(*np.c_[disagree,np.ones(2)])
    line /= np.linalg.norm(line)
    u = unpack(w)
    assert u[0,3]<0 and u[4,3]<0
    def alternate(t):
        v = w.copy()
        q = unpack(v)
        q[0,:3] += t*line/abs(q[0,3])
        q[4,:3] -= t*line/abs(q[4,3])
        q[:] = canonical(v)
        return v
    def valid(v):
        q = unpack(v)
        return (np.array_equal(preact(v,x)>0,gates) and (abs(q[:,2])<=.45).all()
                and (abs(q[:,3])>=.5).all() and (abs(q[:,3])<=1.6).all())
    t = next(t for k in range(1,30) for t in (2.**-k,-2.**-k) if valid(alternate(t)))
    alt = alternate(t)
    delta = max(abs(predict(w,x)-predict(alt,x)))
    assert delta<1e-12
    np.testing.assert_array_equal(predict(alt,x).round(6),y)
    axis = np.linspace(-1,1,401)
    sites = np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
    diff = abs(predict(w,sites)-predict(alt,sites))
    query = sites[diff.argmax():diff.argmax()+1]
    assert diff.max()>1e-5
    def rank(z):
        a = np.c_[z,np.ones(len(z))]
        mask = preact(w,z)>0
        m = (mask[:,:,None]*a[:,None,:]).reshape(len(z),-1)
        return int(np.linalg.matrix_rank(np.c_[m,np.ones(len(z))]))
    result = dict(teacher=w.tolist(),alternate=alt.tolist(),disagree=disagree.tolist(),
                  line=line.tolist(),step=t,observed_max_diff=delta,
                  aligned_distance=alignment(w,alt,x)[1],query=query[0].tolist(),
                  target_at_query=predict(w,query)[0],alternate_at_query=predict(alt,query)[0],
                  initial_rank=rank(x),augmented_rank=rank(np.vstack((x,query))))
    (folder/'witness.json').write_text(json.dumps(result,indent=2)+'\n')

def sign_check(folder):
    seed,n = verify(folder)
    rows = []
    for i in range(1,n+1):
        case = f'G{i:02d}'
        x,y = observations(seed,i,'G')
        w = np.array(json.loads((folder/'answers'/f'{case}.json').read_text()))
        for bias in (False,True):
            # Search only with the 64 observations. Never inspect the target to select.
            best = np.inf
            for pattern in product([1,-1],repeat=6):
                v = w.copy()
                q = unpack(v)
                q[:,:3] *= np.array(pattern[::2])[:,None]
                q[:,3] *= pattern[1::2]
                if bias:
                    v[-1] += np.mean(y-predict(v,x))
                err = mse(predict(v,x),y)
                if err<best:
                    chosen,flips,best = v,pattern,err
            iid,_ = tests(seed,i)
            true = np.array(json.loads((folder/'weights.json').read_text())[case]['target'])
            rows.append(dict(case=case,refit_bias=bias,signs=str(flips),d_change=chosen[-1]-w[-1],
                             train_rmse=np.sqrt(best),test_rmse=np.sqrt(mse(predict(chosen,iid),predict(true,iid))),
                             rel_error=alignment(true,chosen,iid)[1]))
    with (folder/'signs.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    witness(Path('P2'))
    sign_check(Path('P3'))
