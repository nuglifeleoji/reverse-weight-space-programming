"""Fit baselines from public prompts, without access to seed or held-out data."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import numpy as np
from experiment import digest, draw
from rw_metrics import adam
from rw_lm import fit
import geometry

def read_prompt(text):
    head,*rows=text.splitlines()
    if 'Each row is' in head:
        xyf=np.array([row.split() for row in rows],float)
        return xyf[:,:2]/1e5,xyf[:,2]/1e6
    axis=[float(a) for a in head.split('both axes [')[1].split(']')[0].split(',')]
    x=[(a,b) for a in axis for b in axis]
    y=[float(f)/1e6 for row in rows[:len(axis)] for f in row.split()]
    if len(rows)>len(axis):
        a,b,v=re.fullmatch(r'Extra observation: f\*1000000 at \(([^,]+),([^)]+)\) is (-?\d+)\.',rows[-1]).groups()
        x.append((float(a),float(b)))
        y.append(float(v)/1e6)
    return np.array(x),np.array(y)

def train(job):
    block,t,text=job
    x,y=read_prompt(text)
    args=(t['width'],t['activation'])
    def init(stream):
        # Matched starts across interventions and budgets, independent of teacher seed.
        return np.random.default_rng([60317, ('main','panel','rank').index(block),t['index'],stream])
    fits={'random':draw(init(1),t['width']), 'adam4':adam(x,y,init(2),*args),
          'lm8':fit(x,y,init(3),*args)}
    if block=='main':
        fits['adam64']=adam(x,y,init(2),*args,starts=64)
        fits['geometry']=geometry.solve(x,y)[0]
    return t['prompt_digest'],{k:v.tolist() if v is not None else None for k,v in fits.items()}

def controls(root,workers):
    jobs={}
    for name in ('main','rank','panel'):
        folder=root/name
        for t in json.loads((folder/'manifest.json').read_text())['cases']:
            text=(folder/'prompts'/(t['case']+'.txt')).read_text()
            assert digest(text)==t['prompt_digest']
            jobs.setdefault(digest(text),(name,t,text))
    output={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(key,fits) in enumerate(pool.map(train,jobs.values()),1):
            output[key]=fits
            if i%20==0:
                print(i,len(jobs),flush=True)
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    (args.output or args.folder/'fits.json').write_text(json.dumps(controls(args.folder,args.workers),allow_nan=False,indent=2)+'\n')
