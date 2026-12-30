"""Fresh paired validation with the locked P6 rank generator and tests."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from experiment import tests, digest
from rw_audit import audit_case
from rw_controls import train
from rw_design import paired
from rw_metrics import evaluate
from rw_report import paired as compare
from rw_score import dump, ranks, table
from wide import read_answer

def replay(folder):
    seed=int((folder/'seed.txt').read_text())
    manifest=json.loads((folder/'manifest.json').read_text())
    tasks=list(paired(seed))
    if digest(str(seed))!=manifest['commitment'] or manifest['cases']!=[t[0] for t in tasks]:
        raise ValueError('seed or manifest mismatch')
    rows=[]
    fits={}
    audit=dict(scored=0,unlogged=0,unsuccessful_logs=0,single_turn_logs=0,
               flagged_failed_logs=[],manifest_sha256=digest((folder/'manifest.json').read_text()))
    comparison=dict(model=[],adam4=[],lm8=[])
    for t,text,w,x,y in tasks:
        key=t['case']
        info,v=read_answer(folder,t,len(w))
        if info['status']=='pending':
            raise ValueError('trial still pending')
        ans=folder/'answers'/(key+'.json')
        iid,outer=tests(seed,t['index'])
        r=dict(block='validation',**t,**info,prompt=text,w=w.tolist(),x=x.tolist(),y=y.tolist(),
               v=None if v is None else v.tolist(),answer=ans.read_text() if ans.exists() else None)
        _,ctrl=train(('rank',t,text))
        fits[key]=ctrl
        for method in comparison:
            metrics=evaluate(w,v if method=='model' else ctrl[method],x,y,iid,outer,'relu')
            if method=='model':
                r.update(metrics)
            comparison[method].append(dict(case=key,status=info['status'] if method=='model' else 'ok',**metrics))
        audit_case(folder,t,r,seed,audit)
        rows.append(r)
    rows.sort(key=lambda r:(r['group'],r['index']))
    table(folder/'pairs.csv',ranks(rows,seed))
    dump(folder/'results.json',rows)
    dump(folder/'fits.json',fits)
    dump(folder/'audit.json',audit)
    table(folder/'scores.csv',[dict(method=m,**r) for m,rs in comparison.items() for r in rs])
    lines=['# P8 · Independent validation of observation 65','',
           'After seeing P6, we drew 12 fresh pairs with the same generator. A preserves ambiguity. B raises the local rank from 9 to 10. The full denominator includes failures. Complete pairs require two valid answers. We used a two-sided exact McNemar test for recovery at ≤ 1% aligned relative error.','',
           '|Method|Pairs|A recovered|B recovered|A only|B only|p|A behavior|B behavior|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['model','model_valid','adam4','lm8']:
        group=sorted(comparison[name.split('_')[0]],key=lambda r:r['case'])
        samples=list(zip(group[:12],group[12:],strict=True))
        if name=='model_valid':
            samples=[(a,b) for a,b in samples if a['status']==b['status']=='ok']
        summary=compare(samples)
        def count(j,metric):
            return sum(pair[j][metric] for pair in samples)
        label={'model':'Model · all','model_valid':'Model · complete pairs','adam4':'Adam × 4','lm8':'LM × 8'}[name]
        lines.append(f"|{label}|{summary['n']}|{count(0,'close')}|{count(1,'close')}|{summary['left_only']}|{summary['right_only']}|{summary['p']:.6g}|{count(0,'passed')}|{count(1,'passed')}|")
    lines+=['','[Plan](../P8_PLAN.md) · [Pairs](pairs.csv) · [Audit](audit.json) · [Prompts](prompts/) · [Answers](answers/)','',
            'Event and format checks yielded '+', '.join(f'{k} × {v}' for k,v in sorted(Counter(r['status'] for r in rows).items()))+'. The model saw neither candidate network. We chose the queries using both candidates, then randomly designated one as the target. Results apply to these constructed pairs with nearby hinges. We did not test whether a model could choose the informative query.']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':
    replay(Path(sys.argv[1]))
