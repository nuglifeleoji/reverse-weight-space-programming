"""Exploratory main-block checks, added after initial unblinding. No edits to submissions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
from rw_score import read_block, dump, table
from rw_controls import read_prompt
from rw_metrics import evaluate, predict, jacobian
from rw_lm import fit, _iterate, _encode
from experiment import tests, unpack

def run(item):
    i,text,planes=item
    x,y=read_prompt(text)
    init=np.random.default_rng([60317,0,i,3])
    lm=fit(x,y,init,3,'relu',starts=64)
    lm_plane=None
    if planes is not None:
        w=_encode(np.array(planes),'relu')
        lm_plane=_iterate(w,x,y,'relu',150)[0].tolist()
    return dict(lm64=lm.tolist(),geometry_lm=lm_plane)

def posthoc(v,x,y):
    # Independently reverse all incoming vectors or outgoing coefficients.
    best=np.inf
    chosen=flips=None
    if v is not None:
        for pattern in product([1,-1],repeat=6):
            w=np.array(v)
            u=unpack(w)
            u[:,:3]*=np.array(pattern[::2])[:,None]
            u[:,3]*=pattern[1::2]
            loss=np.mean((predict(w,x,'relu')-y)**2)
            if loss<best:
                chosen,flips,best=w,pattern,loss
    return chosen,flips

def main(folder,refit):
    block=folder/'main'
    fname=block/'sensitivity_fits.json'
    if refit:
        fits=json.loads((folder/'fits.json').read_text())
        items=[]
        for t in json.loads((block/'manifest.json').read_text())['cases']:
            p=(block/'prompts'/(t['case']+'.txt')).read_text()
            items.append((t['index'],p,fits[t['prompt_digest']]['geometry']))
        with ProcessPoolExecutor(max_workers=5) as pool:
            dump(fname,list(pool.map(run,items)))
    controls=json.loads(fname.read_text())
    rows=[]
    for seed,r in read_block(folder,'main'):
        x,y,w=map(np.asarray,(r['x'],r['y'],r['w']))
        i=r['index']
        iid,outer=tests(seed,i)
        v,pattern=posthoc(r['v'],x,y)
        design=jacobian(w,x,'relu')
        singular=np.linalg.svd(design,compute_uv=False)
        for tag,vec in dict(raw=r['v'],sign_search=v,**controls[i-1]).items():
            m=evaluate(w,vec,x,y,iid,outer,'relu')
            rows.append(dict(case=r['case'],method=tag,sign_choices=pattern if tag=='sign_search' else '',
                             smallest_sv=singular[-1],**m))
    table(block/'sensitivity.csv',rows)
    for tag in ('raw','sign_search','lm64','geometry_lm'):
        rr=[r for r in rows if r['method']==tag]
        print(tag,sum(r['passed'] for r in rr),sum(r['close'] for r in rr),
              [r['case'] for r in rr if not r['close']][:12])

if __name__=='__main__':
    main(Path(sys.argv[1]),'--refit' in sys.argv)
