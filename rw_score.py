"""Reproduce all P6 scores, verifying the three seed and prompt commitments."""
import csv
from itertools import permutations
import json
import math
from pathlib import Path
import sys
import numpy as np
from experiment import digest, tests
from rw_design import primary, paired, panel, GROUPS
from rw_metrics import evaluate, predict, _canonical
from score import least_squares, nearest, wilson
from wide import read_answer
from rank_probe import make

ORDER=['replication',*GROUPS,'rank_a','rank_b']
DESIGNS=dict(main=primary,panel=panel,rank=paired)

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def read_block(root,name):
    folder=root/name
    seed=int((folder/'seed.txt').read_text())
    manifest=json.loads((folder/'manifest.json').read_text())
    trials=list(DESIGNS[name](seed))
    if digest(str(seed))!=manifest['commitment'] or [r[0] for r in trials]!=manifest['cases']:
        raise ValueError(f'Invalid commitment or trial list in {folder}')
    for t,text,w,x,y in trials:
        key=t['case']
        if (folder/'prompts'/f'{key}.txt').read_text()!=text:
            raise ValueError('changed prompt '+key)
        info,v=read_answer(folder,t,len(w))
        if info['status']=='pending':
            raise RuntimeError(f'unfinished trial {key}')
        log=folder/'logs'/f'{key}.json'
        events=json.loads(log.read_text())['events'] if log.exists() else []
        usage=next((e['usage'] for e in events if e.get('usage')), {})
        ans=folder/'answers'/f'{key}.json'
        detail=dict(block=name,**t,**info,usage=usage,prompt=text,
                    answer=ans.read_text() if ans.exists() else None,
                    w=w.tolist(),x=x.tolist(),y=y.tolist(),v=None if v is None else v.tolist())
        yield seed,detail

def functional(fn,x,y,iid,ood,y1,y2,ref):
    err=np.mean((fn(iid)-y1)**2)
    reduction=1-err/ref
    r2=1-err/np.var(y1)
    return dict(passed=bool(r2>=.99 and reduction>=.9),close=False,
                iid_rmse=float(np.sqrt(err)),iid_r2=float(r2),
                ood_r2=float(1-np.mean((fn(ood)-y2)**2)/np.var(y2)),
                obs_rmse=float(np.sqrt(np.mean((fn(x)-y)**2))),reduction=float(reduction),
                gate=None,rel_error=None)

def canonical_order(ref,vec):
    a=_canonical(ref,'relu')
    b=_canonical(vec,'relu') if vec is not None else None
    if b is None:
        return None
    perm=min(permutations(range(3)),key=lambda p:np.linalg.norm(a[0]-b[0][list(p)]))
    return np.r_[b[0][list(perm)].flatten(),b[1]]

def perturb(base,changed):
    w=base['w']
    delta=canonical_order(w,changed['w'])-canonical_order(w,w)
    j=int(np.argmax(abs(delta)))
    record=dict(index=base['index'],target_coordinate=j+1,unit=j//4+1,delta=float(delta[j]),
                estimated_coordinate=None,estimated_delta=None,relative_delta_error=None,
                localized=False,hit=False)
    first,second=[canonical_order(w,t['v']) for t in (base,changed)]
    if first is not None and second is not None:
        est=second-first
        k=int(np.argmax(abs(est)))
        located=bool(k==j and delta[j]*est[j]>0)
        err=float(np.linalg.norm(est-delta)/np.linalg.norm(delta))
        record.update(estimated_coordinate=k+1,estimated_delta=float(est[j]),
                      relative_delta_error=err,localized=located,hit=located and err<=.1)
    return record

def measurements(detail,seed,fits,other):
    w,x,y=map(np.asarray,(detail['w'],detail['x'],detail['y']))
    kind=detail['activation']
    iid,ood=tests(seed,detail['index'])
    truth,outer=predict(w,iid,kind),predict(w,ood,kind)
    def score(v):
        return evaluate(w,v,x,y,iid,ood,kind)
    affine=least_squares(x,y,1)
    ref=np.mean((truth-affine(iid))**2)
    scores=dict(model=score(detail['v']))
    detail.update(scores['model'])
    for method,v in fits[detail['prompt_digest']].items():
        scores[method]=score(v)
    scores['shifted']=score(other['v'])
    for method,fn in [('affine',affine),('quadratic',least_squares(x,y,2)),
                      ('nearest',lambda z:nearest(x,y,z))]:
        scores[method]=functional(fn,x,y,iid,ood,truth,outer,ref)
    for method,s in scores.items():
        yield dict(block=detail['block'],case=detail['case'],group=detail['group'],method=method,
                   **{k:s[k] for k in ('passed','close','iid_rmse','iid_r2','ood_r2','obs_rmse','reduction','gate','rel_error')})

def median(rows,k):
    vals=[r[k] for r in rows if r.get(k) is not None]
    return float(np.median(vals)) if vals else None

def exact(b,c):
    n=b+c
    return min(1.,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)

def summarize(rows,controls):
    results=[]
    for group in ORDER:
        block=[r for r in rows if r['group']==group]
        if not block:
            continue
        records=[r for r in controls if r['group']==group]
        for method in dict.fromkeys(r['method'] for r in records):
            cases=[r for r in records if r['method']==method]
            n=len(cases)
            ok=sum(r['iid_rmse'] is not None for r in cases)
            count=sum(r['close'] for r in cases)
            lo,hi=wilson(count,n)
            results.append(dict(group=group,method=method,n=n,valid=ok,
                passed=sum(r['passed'] for r in cases),close=count,lower95=lo,upper95=hi,
                at_1e_5=sum(r['rel_error'] is not None and r['rel_error']<=1e-5 for r in cases),
                at_1e_3=sum(r['rel_error'] is not None and r['rel_error']<=1e-3 for r in cases),
                at_1e_1=sum(r['rel_error'] is not None and r['rel_error']<=.1 for r in cases),
                **{k:median(cases,k) for k in ('iid_rmse','iid_r2','ood_r2','gate','rel_error')},
                tokens=median(block,'reasoning_tokens') if method=='model' else None,
                seconds=median([r for r in block if r['status']=='ok'],'seconds') if method=='model' else None))
    return results

def ranks(rows,seed):
    pairs=[]
    for left,right in zip([r for r in rows if r['group']=='rank_a'],[r for r in rows if r['group']=='rank_b'],strict=True):
        assert left['index']==right['index'] and left['w']==right['w']
        case=make(seed,left['index'])
        w,alt=case['w'],case['alt']
        iid,ood=tests(seed,left['index'])
        query=np.array([case['a'],case['b']])
        ga,gb=abs(predict(w,query,'relu')-predict(alt,query,'relu'))
        item=dict(index=left['index'],gap_a=float(ga),gap_b=float(gb))
        for key,r in [('a',left),('b',right)]:
            x=np.array(r['x'])
            alt_error=evaluate(alt,r['v'],x,r['y'],iid,ood,'relu')['rel_error']
            item.update({f'{key}_status':r['status'],f'{key}_rank':r['rank'],
                         f'{key}_close':r['close'],f'{key}_error':r['rel_error'],
                         f'{key}_alt_error':alt_error})
        pairs.append(item)
    return pairs

def replay(root):
    fits=json.loads((root/'fits.json').read_text())
    data=[t for name in DESIGNS for t in read_block(root,name)]
    data.sort(key=lambda t:(ORDER.index(t[1]['group']),t[1]['index']))
    rows=[r for _,r in data]
    groups={g:[r for r in rows if r['group']==g] for g in ORDER}
    controls=[]
    for seed,r in data:
        peers=groups[r['group']]
        shifted=peers[r['index']%len(peers)]
        controls.extend(measurements(r,seed,fits,shifted))
    dump(root/'results.json',rows)
    table(root/'scores.csv',controls)
    stats=summarize(rows,controls)
    table(root/'groups.csv',stats)
    changes=[perturb(a,b) for a,b in zip(groups['grid'],groups['perturb'],strict=True)]
    table(root/'perturb.csv',changes)
    pairs=ranks(rows,next(seed for seed,r in data if r['block']=='rank'))
    table(root/'pairs.csv',pairs)
    for s in stats:
        if s['method']=='model':
            print(s['group'],s['n'],s['valid'],s['passed'],s['close'],s['rel_error'])

if __name__=='__main__':
    replay(Path(sys.argv[1]))
