"""Small vector plot of the hinge locations. Does not fit or change answers."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from experiment import observations, unpack, verify
from score import parse

def segment(a,b,h,c):
    # Clip ax+by+h=0 against the unit square.
    pts = []
    for s in (-1,1):
        if b and abs((a*s+h)/b)<=1:
            pts.append((s,-(a*s+h)/b))
        if a and abs((b*s+h)/a)<=1:
            pts.append((-(b*s+h)/a,s))
    if len(pts)<2:
        return None
    p = np.array(pts[0])
    q = max(pts,key=lambda pt:np.linalg.norm(pt-p))
    return np.array([p,q])

def render(folder):
    seed,n = verify(folder)
    ws = json.loads((folder/'weights.json').read_text())
    with (folder/'scores.csv').open() as f:
        scores = {r['case']:r for r in csv.DictReader(f) if r['method']=='model'}
    width,height = 972,134+((len(scores)+2)//3)*339
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif" fill="#192c40">',
           '<rect width="100%" height="100%" fill="#f6f7f9"/>',
           '<text x="28" y="39" font-size="24" font-weight="700">Did the model find the hinges?</text>',
           '<text x="28" y="68" font-size="15">Each panel spans [−1, 1]². Dots show observations. Lines mark zero preactivation.</text>',
           '<path d="M28 94h38" stroke="#127b79" stroke-width="4"/>',
           '<text x="76" y="99" font-size="15">Target</text>',
           '<path d="M166 94h38" stroke="#c3411f" stroke-width="3" stroke-dasharray="7 4"/>',
           '<text x="214" y="99" font-size="15">Guess</text>',
           '<text x="335" y="99" font-size="15">ε = relative parameter error after alignment</text>']
    for k,key in enumerate(sorted(scores, key=lambda a:(a[0]!='R',a))):
        s = scores[key]
        col,row = k%3,k//3
        out.append(f'<g transform="translate({30+col*320},{145+row*339})">')
        label = 'Random' if key[0]=='R' else 'Grid'
        out.append(f'<text font-size="16" font-weight="650">{label} · {key[1:]}</text>')
        if s['rel_error']:
            out.append(f'<text x="270" text-anchor="end" font-size="15">ε = {float(s["rel_error"]):.3g}</text>')
        out.append('<g transform="translate(0,14)"><rect width="270" height="270" fill="white" stroke="#c3cdd5"/>')
        x,_ = observations(seed,int(key[1:]),key[0])
        for a,b in x:
            out.append(f'<circle cx="{135*(1+a):.2f}" cy="{135*(1-b):.2f}" r="2" fill="#b3bfca"/>')
        answer,_ = parse(folder/'answers'/f'{key}.json',len(ws[key]['target'])//4)
        for w,style in [(ws[key]['target'],'stroke="#127b79" stroke-width="4"'),
                        (answer,'stroke="#c3411f" stroke-width="2.5" stroke-dasharray="7 4"')]:
            if w is None:
                continue
            for unit in unpack(w):
                seg = segment(*unit)
                if seg is not None:
                    a,b,c,d = (135*(1+seg*[1,-1])).ravel()
                    out.append(f'<path d="M{a:.3f} {b:.3f}L{c:.3f} {d:.3f}" {style}/>')
        out.append('</g>')
        if s['iid_rmse']:
            out.append(f'<text y="306" font-size="14">Test RMSE {float(s["iid_rmse"]):.3g}  ·  {"Pass" if s["passed"]=="True" else "Fail"}</text>')
        else:
            out.append('<text y="306">Missing or invalid</text>')
        out.append('</g>')
    out.append('</svg>')
    (folder/'hinges.svg').write_text('\n'.join(out)+'\n')

if __name__=='__main__':
    render(Path(sys.argv[1]))
