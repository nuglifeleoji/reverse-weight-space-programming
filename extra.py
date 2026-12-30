"""Score the two exploratory 65-point cases, keeping the prior 64 unchanged."""
import csv
import json
from pathlib import Path
import numpy as np
from experiment import observations, preact, predict, prompt, tests, verify
from score import alignment, least_squares, mse, parse

def extra():
    seed,_ = verify(Path('P2'))
    w = np.array(json.loads(Path('P2/weights.json').read_text())['G02']['target'])
    x,y = observations(seed,2,'G',6)
    iid,outer = tests(seed,2)
    truth,other = predict(w,iid),predict(w,outer)
    base = prompt(seed,2,'G',6).replace('64 observations','65 observations')
    rows = []
    for key,point in [('A',[0,0]),('B',[-0.2,0.995])]:
        z = np.vstack((x,point))
        label = round(predict(w,z)[-1]*1e6)
        labels = np.r_[y,label/1e6]
        expected = base+f'\nExtra observation: f*1000000 at ({point[0]},{point[1]}) is {label}.'
        assert Path(f'P4/prompts/{key}.txt').read_text()==expected
        fit,status = parse(Path(f'P4/answers/{key}.json'),6)
        a = np.c_[z,np.ones(len(z))]
        mask = preact(w,z)>0
        m = (mask[:,:,None]*a[:,None,:]).reshape(len(z),-1)
        rank = np.linalg.matrix_rank(np.c_[m,np.ones(len(z))])
        row = dict(case=key,status=status,rank=rank,passed=False,close=False,obs_rmse=None,
                   query_abs_error=None,iid_rmse=None,iid_r2=None,ood_r2=None,reduction=None,
                   gate=None,rel_error=None)
        rows.append(row)
        if status!='ok':
            continue
        err = mse(predict(fit,iid),truth)
        ref = mse(least_squares(z,labels,1)(iid),truth)
        r2 = 1-err/np.var(truth)
        gate,rel = alignment(w,fit,iid)
        row.update(passed=r2>=.99 and err<=.1*ref,close=rel is not None and rel<=.01,
                   obs_rmse=np.sqrt(mse(labels,predict(fit,z))),
                   query_abs_error=abs(predict(fit,z)[-1]-predict(w,z)[-1]),
                   iid_rmse=np.sqrt(err),iid_r2=r2,ood_r2=1-mse(other,predict(fit,outer))/np.var(other),
                   reduction=1-err/ref,gate=gate,rel_error=rel)
    with Path('P4/scores.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    extra()
