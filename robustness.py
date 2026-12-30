"""Post-hoc sensitivity to Adam initialization budget. No model answer is used for fitting."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from experiment import observations, predict, rng, tests, verify
from score import adam, alignment, least_squares, mse

def sweep(folder):
    seed,_ = verify(folder)
    targets = json.loads((folder/'weights.json').read_text())
    rows = []
    for case,record in targets.items():
        w = record['target']
        h = len(w)//4
        i = int(case[1:])
        x,y = observations(seed,i,case[0],h)
        iid,outer = tests(seed,i)
        truth,extra = predict(w,iid),predict(w,outer)
        ref = mse(truth,least_squares(x,y,1)(iid))
        wide = adam(x,y,rng(seed,i,4),width=h,starts=64)
        for starts,fit in [(4,record['adam']),(64,wide)]:
            err = mse(predict(fit,iid),truth)
            gate,rel = alignment(w,fit,iid)
            r2 = 1-err/np.var(truth)
            rows.append(dict(case=case,starts=starts,train_rmse=np.sqrt(mse(y,predict(fit,x))),
                             test_rmse=np.sqrt(err),test_r2=r2,passed=r2>=.99 and err<=.1*ref,
                             outer_r2=1-mse(predict(fit,outer),extra)/np.var(extra),
                             gate=gate,rel_error=rel,close=rel is not None and rel<=.01,
                             vector=json.dumps(list(map(float,fit)))))
        if rows[-1]['train_rmse']>rows[-2]['train_rmse']+1e-8:
            raise ValueError('inconsistent initialization sequence')
    with (folder/'restarts.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for arm in sorted(set(k[0] for k in targets)):
        for starts in (4,64):
            block = [r for r in rows if r['case'][0]==arm and r['starts']==starts]
            print(arm,starts,len(block),'passed',sum(r['passed'] for r in block),
                  'close',sum(r['close'] for r in block),'median RMSE',np.median([r['test_rmse'] for r in block]))

if __name__=='__main__':
    sweep(Path(sys.argv[1]))
