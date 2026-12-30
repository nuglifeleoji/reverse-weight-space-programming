"""Generate human-readable descriptive tables from a sealed replay."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from rw_score import ORDER,exact,median,summarize,table

LABELS={
'replication':'Primary · random inputs','grid':'8 × 8 grid','prev':'GPT-6.2 Astra','sol':'GPT-6.1 Sol',
'leaky':'Leaky ReLU','tanh':'Tanh','sigmoid':'Sigmoid','gelu':'GELU','silu':'SiLU',
'low':'Low effort','w6':'ReLU · 25 parameters','w12':'ReLU · 49 parameters','perturb':'One bias changed',
'coarse':'Three decimal places','noise':'Noise σ = 0.001','small':'16 observations',
'rank_a':'A · ambiguity preserved','rank_b':'B · rank increased'}
NAMES={'model':'Model','affine':'Affine regression','quadratic':'Quadratic regression','nearest':'Nearest neighbor',
       'random':'Random network','shifted':'Mismatched answer','geometry':'Piecewise planar fit',
       'adam4':'Adam × 4','adam64':'Adam × 64','lm8':'LM × 8'}

def csvdata(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def val(x):
    return '—' if x is None else f'{float(x):.4g}'

def rate(rows,key):
    return f"{sum(bool(r[key]) for r in rows)}/{len(rows)}"

def paired(rows):
    aonly=sum(a['close'] and not b['close'] for a,b in rows)
    bonly=sum(b['close'] and not a['close'] for a,b in rows)
    return dict(n=len(rows),left_only=aonly,right_only=bonly,
                both=sum(a['close'] and b['close'] for a,b in rows),
                neither=sum(not a['close'] and not b['close'] for a,b in rows),
                p=exact(aonly,bonly))

def report(root):
    data=json.loads((root/'results.json').read_text())
    groups={g:[r for r in data if r['group']==g] for g in ORDER}
    main=groups['replication']
    stats=csvdata(root/'groups.csv')
    s={(r['group'],r['method']):r for r in stats}
    mainstat=s['replication','model']
    lines=['# P6 · Results by condition','',
           'All scheduled trials count toward the denominator. Valid responses passed event and format checks. Behavior requires in-distribution R² ≥ 0.99 and at least 90% lower MSE than affine regression. Recovery requires aligned relative parameter error ≤ 1%. Wilson intervals use the number of teachers per condition. Medians use observed values only.','',
           '|Condition|Valid|Behavior|Recovery|95% CI for recovery|Recovery among valid|Median relative error|Median test RMSE|Median reasoning tokens|',
           '|---|---:|---:|---:|---|---:|---:|---:|---:|']
    for g,rs in groups.items():
        z=s[g,'model']
        valid=[r for r in rs if r['status']=='ok']
        lines.append(f"|{LABELS[g]}|{len(valid)}/{len(rs)}|{rate(rs,'passed')}|{rate(rs,'close')}|"
                     f"{float(z['lower95']):.1%}–{float(z['upper95']):.1%}|"
                     f"{rate(valid,'close') if valid else '—'}|{val(median(valid,'rel_error'))}|"
                     f"{val(median(valid,'iid_rmse'))}|{val(median(valid,'reasoning_tokens'))}|")
    lines+=['','## Controls on the primary sample','',
            'All methods receive the same observations and use the same test sets. The threshold columns count aligned relative errors at or below each cutoff. Methods without comparable parameters have behavior scores only.','',
            '|Method|Behavior|≤ 10⁻⁵|≤ 0.001|≤ 0.01|≤ 0.1|Median test RMSE|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for key,label in NAMES.items():
        r=s['replication',key]
        rates='|'.join(r[k] for k in ('at_1e_5','at_1e_3','close','at_1e_1')) if r['rel_error'] else '—|—|—|—'
        lines.append(f"|{label}|{r['passed']}/{r['n']}|{rates}|{val(r['iid_rmse'] or None)}|")
    lines+=['','## Local rank on the primary sample','',
            '|Rank / degrees of freedom|Trials|Valid|Behavior|Recovery|','|---|---:|---:|---:|---:|']
    for rk in sorted(set(r['rank'] for r in main)):
        rs=[r for r in main if r['rank']==rk]
        lines.append(f"|{rk} / 10|{len(rs)}|{sum(r['status']=='ok' for r in rs)}|{rate(rs,'passed')}|{rate(rs,'close')}|")
    lines+=['','## Paired comparisons','',
            'Each pair falls into one of four mutually exclusive recovery outcomes. The A/B comparison uses a two-sided exact McNemar test. Where applicable, we also report results restricted to pairs with two valid responses. The other small comparisons are exploratory.','',
            '|Left → right|Pairs|Left only|Right only|Both|Neither|p|','|---|---:|---:|---:|---:|---:|---:|']
    comps=[]
    for g in ['rank_b',*ORDER[2:-2]]:
        left='rank_a' if g=='rank_b' else 'grid'
        pairs=list(zip(groups[left],groups[g],strict=True))
        for mode in ('all','valid'):
            subset=pairs if mode=='all' else [(a,b) for a,b in pairs if a['status']==b['status']=='ok']
            p=paired(subset)
            comps.append(dict(left=left,right=g,subset=mode,**p))
            if mode=='valid' and len(subset)==len(pairs):
                continue
            desc=LABELS[left]+' → '+LABELS[g]+(' (complete pairs)' if mode=='valid' else '')
            prob=val(p['p']) if left=='rank_a' and subset else '—'
            lines.append(f"|{desc}|{p['n']}|{p['left_only']}|{p['right_only']}|{p['both']}|{p['neither']}|{prob}|")
    table(root/'contrasts.csv',comps)
    changes=csvdata(root/'perturb.csv')
    lines+=['','## Locating a perturbation','',
            f"Of {len(changes)} pairs of independent answers, {sum(c['localized']=='True' for c in changes)} identified the correct coordinate and sign. "
            f"In {sum(c['hit']=='True' for c in changes)} pairs the relative error of the change vector was also ≤ 10%. [Per-pair estimates](perturb.csv).",
            '','## Collection and missing data','',
            '|Condition|Status and count|','|---|---|']
    for g,rs in groups.items():
        counts=Counter(r['status'] for r in rs)
        lines.append('|'+LABELS[g]+'|'+', '.join(f'{k} {v}' for k,v in sorted(counts.items()))+'|')
    total=Counter()
    for r in data:
        total.update({k:v for k,v in r['usage'].items() if isinstance(v,int)})
    lines+=['',f"We received {sum(r['status']=='ok' for r in data)} valid answers across {len(data)} scheduled trials. "
            f"The {sum(bool(r['usage']) for r in data)} usage records include {total['input_tokens']:,} input and {total['output_tokens']:,} output tokens, "
            f"including {total['reasoning_output_tokens']:,} reasoning tokens. Token counts alone do not measure subscription usage.",
            '','[Offline explorer](explorer.html) · [Scores](scores.csv) · [Group statistics](groups.csv) · [Audit](audit.json) · [Replay](REPLAY.md)']
    (root/'summary.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    report(Path(sys.argv[1]))
