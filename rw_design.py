"""Deterministic design shared by prompt preparation and post-lock replay."""
from pathlib import Path
import json
import numpy as np
from experiment import draw, observations, rng, prompt, digest
from rw_collect import write

MODEL='gpt-6.3-astra'

def row(case,group,i,text,width=3,activation='relu',effort='high',model=MODEL):
    return dict(case=case,group=group,index=i,model=model,effort=effort,width=width,
                activation=activation,prompt_digest=digest(text))

def primary(seed):
    for i in range(1,101):
        text=prompt(seed,i,'R')
        w=draw(rng(seed,i,0))
        x,y=observations(seed,i,'R')
        yield row(f'R{i:03}','replication',i,text),text,w,x,y

def freeze(folder,seed,design):
    folder.mkdir(parents=True)
    for name in ['answers','logs','prompts']:
        (folder/name).mkdir()
    cases=[]
    for t,text,*_ in design(seed):
        with (folder/'prompts'/(t['case']+'.txt')).open('x') as f:
            f.write(text)
        cases.append(t)
    write(folder/'manifest.json',dict(commitment=digest(str(seed)),numpy=np.__version__,cases=cases))

def paired(seed):
    from rank_probe import make
    from experiment import predict
    for i in range(1,13):
        spec = make(seed,i)
        for key in ('ab' if i%2 else 'ba'):
            text=spec['prompt_'+key]
            x=np.vstack((spec['x'],spec[key]))
            w=spec['w']
            yield row(f'{key.upper()}{i:02}','rank_'+key,i,text),text,w,x,predict(w,x).round(6)

FORMULAS = {
 'relu':'max(0,a*x+b*y+h)',
 'leaky':'max(z,0.1*z) where z=a*x+b*y+h',
 'tanh':'tanh(a*x+b*y+h)',
 'sigmoid':'sigmoid(a*x+b*y+h) where sigmoid(z)=1/(1+exp(-z))',
 'silu':'silu(a*x+b*y+h) where silu(z)=z/(1+exp(-z))',
 'gelu':'gelu(a*x+b*y+h) where gelu(z)=z*Phi(z) and Phi is the standard normal CDF',
}
GROUPS = ('grid','low','prev','sol','w6','w12','leaky','tanh','sigmoid',
          'silu','gelu','perturb','coarse','noise','small')

def panel_case(seed,i,group):
    from rw_metrics import predict
    width={'w6':6,'w12':12}.get(group,3)
    model={'prev':'gpt-6.2-astra','sol':'gpt-6.1-sol'}.get(group,MODEL)
    activation=group if group in FORMULAS else 'relu'
    w=draw(rng(seed,i,0),width)
    if group=='perturb':
        r=rng(seed,i,30)
        idx=4*r.integers(3)+2
        w[idx]+=r.choice([-.03,.03])
    x=observations(seed,i,'G')[0]
    precision=3 if group=='coarse' else 6
    text=prompt(seed,i,'G',width)
    head=text.splitlines()[0].replace(FORMULAS['relu'],FORMULAS[activation])
    if group=='small':
        x=x.reshape(8,8,2)[::2,::2].reshape(-1,2)
        head=head.replace("64 observations","16 observations").replace(
            "[-1,-.71429,-.42857,-.14286,.14286,.42857,.71429,1]",
            "[-1,-.42857,.14286,.71429]")
    values=predict(w,x,activation)
    if group=='noise':
        values+=rng(seed,i,31).normal(0,.001,len(x))
        head+=' Observations have independent additive Gaussian noise of SD 0.001 before scaling.'
    y=values.round(precision)
    side=int(len(x)**.5)
    rows=np.rint(y*1e6).astype(int).reshape(side,side)
    text=head+'\n'+'\n'.join(' '.join(map(str,row)) for row in rows)
    t=row(f'{group}-{i:02}',group,i,text,width,activation,'low' if group=='low' else 'high',model)
    return t,text,w,x,y

def panel(seed):
    # A randomized order within teacher blocks balances early service interruptions.
    for i in range(1,9):
        for group in rng(seed,i,32).permutation(GROUPS):
            yield panel_case(seed,i,str(group))
