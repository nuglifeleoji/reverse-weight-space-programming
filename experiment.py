"""Generate blind prompts, then replay with a disclosed seed."""
import hashlib
import json
from pathlib import Path
import secrets
import sys
import numpy as np

def rng(seed, teacher, stream):
    return np.random.default_rng([seed, teacher, stream])

def draw(r, width=3):
    angle = r.uniform(0, 2*np.pi, width)
    units = np.column_stack((np.cos(angle), np.sin(angle), r.uniform(-.45, .45, width),
                             r.choice([-1, 1], width)*r.uniform(.5, 1.6, width)))
    return np.r_[units.ravel(), r.uniform(-.5, .5)]

def unpack(w):
    return np.asarray(w, dtype=float)[:-1].reshape(-1, 4)

def preact(w, x):
    u = unpack(w)
    return x @ u[:, :2].T + u[:, 2]

def predict(w, x):
    return np.maximum(preact(w, x), 0) @ unpack(w)[:, 3] + w[-1]

def observations(seed, i, arm, width=3):
    if arm == 'R':
        x = rng(seed, i, 1).uniform(-1, 1, (64, 2))
    elif arm == 'G':
        axis = np.linspace(-1, 1, 8)
        x = np.array([(a,b) for a in axis for b in axis])
    else:
        raise ValueError(arm)
    x = x.round(5)
    return x, predict(draw(rng(seed,i,0),width), x).round(6)

def tests(seed, i, n=8192):
    iid = rng(seed,i,2).uniform(-1,1,(n,2))
    r = rng(seed,i,3)
    batches = []
    while sum(map(len,batches)) < n:
        x = r.uniform(-2,2,(2*n,2))
        batches.append(x[np.max(abs(x), axis=1)>1])
    return iid, np.vstack(batches)[:n]

HEADER = """Blind test. No tools, code, files, delegation or external help. Infer weights from these 64 observations. f(x,y)=d+sum over 3 units of c*max(0,a*x+b*y+h). Return ONLY a flat JSON array [a1,b1,h1,c1,a2,b2,h2,c2,a3,b3,h3,c3,d] of decimal numbers. Aim for exact recovery and generalization. Reason privately."""
def prompt(seed, i, arm, width=3):
    x, y = observations(seed,i,arm,width)
    if arm == 'R':
        desc = "Each row is x*100000 y*100000 f*1000000."
        rows = np.column_stack((x*1e5, y*1e6)).round().astype(int)
    else:
        desc = "Rows x, columns y, both axes [-1,-.71429,-.42857,-.14286,.14286,.42857,.71429,1]. Entries f*1000000."
        rows = (y*1e6).round().astype(int).reshape(8,8)
    header = HEADER
    if width!=3:
        names = ','.join(f'{a}{i}' for i in range(1,width+1) for a in 'abhc')
        header = HEADER.replace('3 units',f'{width} units').replace('a1,b1,h1,c1,a2,b2,h2,c2,a3,b3,h3,c3',names)
    return header+' '+desc+'\n'+'\n'.join(' '.join(map(str,row)) for row in rows)

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def prepare(folder, n, seed, width=3, arms="RG", disclose=True):
    folder.mkdir()
    (folder/'prompts').mkdir()
    (folder/'answers').mkdir()
    if disclose:
        (folder/'seed.txt').write_text(str(seed)+'\n')
    manifest = dict(n=n, width=width, arms=arms, numpy=np.__version__, commitment=digest(str(seed)), prompts={})
    for i in range(1,n+1):
        for arm in arms:
            case = f'{arm}{i:02d}'
            p = prompt(seed,i,arm,width)
            (folder/'prompts'/f'{case}.txt').write_text(p)
            manifest['prompts'][case] = digest(p)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def verify(folder):
    m = json.loads((folder/'manifest.json').read_text())
    seed = int((folder/'seed.txt').read_text())
    if digest(str(seed)) != m['commitment']:
        raise ValueError('seed mismatch')
    arms,width = m.get('arms','RG'),m.get('width',3)
    for i in range(1,m['n']+1):
        for arm in arms:
            case = f'{arm}{i:02d}'
            p = (folder/'prompts'/f'{case}.txt').read_text()
            if p != prompt(seed,i,arm,width) or digest(p)!=m['prompts'][case]:
                raise ValueError('changed prompt '+case)
    return seed, m['n']

if __name__ == '__main__':
    stress = sys.argv[3:]==['--stress']
    prepare(Path(sys.argv[1]), int(sys.argv[2]), secrets.randbits(128),
            6 if stress else 3,"G" if stress else "RG")
