"""Log-scale paired error chart for the independent validation."""
import csv
from math import log10, ceil
from pathlib import Path
import sys

def render(folder):
    with (folder/'pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    valid=[r for r in pairs if r['a_error'] and r['b_error']]
    n=len(valid)
    lo=min([-7]+[int(log10(max(float(r[k]),1e-14)))-1 for r in valid for k in ('a_error','b_error')])
    hi=max([0]+[ceil(log10(max(float(r[k]),1e-14))) for r in valid for k in ('a_error','b_error')])
    def pos(x):
        return 84+(log10(max(x,1e-14))-lo)/(hi-lo)*810
    yend=150+33*n
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {yend+73}" fill="#17303b" font-family="system-ui,sans-serif">',
           '<title>Changing one observation in paired network recovery</title>',
           f'<rect width="980" height="{yend+73}" fill="#fafaf6"/>',
           '<text x="38" y="46" font-weight="700" font-size="26">Changing just one of 65 observations</text>',
           '<text x="38" y="77" font-size="16">Aligned weight error by teacher, log scale. Smaller values indicate closer recovery.</text>',
           '<circle cx="45" cy="111" r="6" fill="#aa491c"/><text x="60" y="117" font-size="16">A · ambiguity remains</text>',
           '<path d="M296 103l8 8 -8 8 -8 -8Z" fill="#00685d"/><text x="312" y="117" font-size="16">B · separates candidates</text>',
           f'<rect x="84" y="138" width="{pos(.01)-84}" height="{yend-138}" fill="#e1f1ea"/>',
           f'<text x="{pos(.01)+10}" y="118" font-size="15" font-weight="600">1% threshold</text>']
    for k in range(lo,hi+1):
        p=pos(10.**k)
        color='#24414b' if k==-2 else '#c6d3d4'
        parts+= [f'<path d="M{p} 138V{yend}" stroke="{color}" stroke-width="1.25"/>',
                 f'<text x="{p}" y="{yend+26}" text-anchor="middle" font-size="14">{10**(k+2):g}%</text>']
    for j,r in enumerate(valid):
        y=157+j*33
        a,b=pos(float(r['a_error'])),pos(float(r['b_error']))
        parts+=[f'<text x="38" y="{y+5}" font-size="14">{int(r["index"]):02}</text>',
                f'<path d="M{a} {y}H{b}" stroke="#879b9e" stroke-width="2.5"/>',
                f'<circle cx="{a}" cy="{y}" r="6" fill="#aa491c"><title>A {float(r["a_error"]):.5%}</title></circle>',
                f'<path d="M{b} {y-8}l8 8 -8 8 -8 -8Z" fill="#00685d"><title>B {float(r["b_error"]):.5%}</title></path>']
    parts+=[f'<text x="38" y="{yend+57}" font-size="13" fill="#46636b">RWSP  /  Independent replication · {n} complete pairs of {len(pairs)} · Oracle-selected queries · 13 parameters</text>','</svg>']
    (folder/'pairs.svg').write_text('\n'.join(parts)+'\n')

if __name__=='__main__':
    render(Path(sys.argv[1]))
