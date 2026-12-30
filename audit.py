"""Secondary checks. Independently parse observations and evaluate via scalar arithmetic."""
import csv
from itertools import permutations
import json
from math import sqrt, dist
from pathlib import Path
import sys
import numpy as np
from experiment import tests, verify

def forward(w,x):
    return [w[-1]+sum(w[j+3]*max(0,w[j]*a+w[j+1]*b+w[j+2])
                      for j in range(0,len(w)-1,4)) for a,b in x]

def read_rows(p):
    header,*body = p.read_text().splitlines()
    numbers = np.array([s.split() for s in body],float)
    if 'both axes' in header:
        axis = json.loads(header.split('both axes ')[1].split('].')[0].replace('-.','-0.').replace(',.',',0.')+']')
        return np.array([(a,b) for a in axis for b in axis]),numbers.flatten()/1e6
    return numbers[:,:2]/1e5,numbers[:,2]/1e6

def audit(folder):
    seed,_ = verify(folder)
    weights = json.loads((folder/'weights.json').read_text())
    with (folder/'scores.csv').open() as f:
        scores = {r['case']:r for r in csv.DictReader(f) if r['method']=='model'}
    rows = []
    for case,record in weights.items():
        w = record['target']
        h = len(w)//4
        x,y = read_rows(folder/'prompts'/f'{case}.txt')
        np.testing.assert_array_equal(np.round(forward(w,x.tolist()),6),y)
        # With gates fixed, absorb each |c| into (a,b,h). This is an oracle
        # diagnostic of local identifiability, never a solver input.
        a = np.c_[x,np.ones(len(x))]
        active = (a @ np.reshape(w[:-1],(h,4))[:,:3].T)>0
        design = np.c_[(active[:,:,None]*a[:,None,:]).reshape(len(x),-1),np.ones(len(x))]
        row = dict(case=case,local_rank=np.linalg.matrix_rank(design),
                   degrees=design.shape[1],condition=np.linalg.cond(design),
                   patterns=len(np.unique(active,axis=0)),raw_permuted_error=None,
                   max_abs_iid=None,max_abs_outer=None)
        rows.append(row)
        s = scores[case]
        if s['status']!='ok':
            continue
        v = json.loads((folder/'answers'/f'{case}.json').read_text())
        assert len(w)==len(v)
        raw = min(dist(w,[v[i*4+j] for i in perm for j in range(4)]+[v[-1]])
                  for perm in permutations(range(h)))
        row['raw_permuted_error'] = raw/sqrt(sum(t*t for t in w))
        iid,outer = tests(seed,int(case[1:]))
        for z,field,r2 in [(iid,'max_abs_iid','iid_r2'),(outer,'max_abs_outer','ood_r2')]:
            true = np.array(forward(w,z.tolist()))
            errors = true-forward(v,z.tolist())
            row[field] = max(abs(errors))
            mse = errors@errors/len(z)
            np.testing.assert_allclose(1-mse/np.var(true),float(s[r2]),atol=1e-12)
            if field=='max_abs_iid':
                np.testing.assert_allclose(sqrt(mse),float(s['iid_rmse']),atol=1e-12)
    with (folder/'audit.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    audit(Path(sys.argv[1]))
