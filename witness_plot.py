"""Vector chart for the non-identifiability example. No plotting dependencies."""
import json
from pathlib import Path
import numpy as np
from experiment import predict

def render():
    data = json.loads(Path('P2/witness.json').read_text())
    a,b = data['teacher'],data['alternate']
    def gap(z):
        return abs(predict(a,z)-predict(b,z))
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 545" font-family="system-ui,sans-serif" fill="#192c40">
    <title>Two distinct networks agree at every sampled point</title>
    <desc>The narrow strip of disagreement between the two networks slips through the 8 by 8 sampling grid. The right chart shows a slice across the top of the strip.</desc>
    <rect width="980" height="545" fill="#f8f8f5"/>
    <text x="46" y="46" font-size="26" font-weight="700">Two networks, the same 64 answers</text>
    <text x="46" y="76" font-size="16">The colored strip shows where the predictions diverge. Every grid point misses it.</text>
    <text x="56" y="116" font-size="16" font-weight="600">Absolute gap across the input square</text>
    <text x="550" y="116" font-size="16" font-weight="600">Slice at y = 0.995</text>
    <g transform="translate(56,146)">
    <rect width="340" height="340" fill="#fff" stroke="#bcc9cc"/>''']
    axis = np.linspace(-1,1,341)
    # Merge adjacent pixels in each row into runs with equal color bins.
    z = np.stack(np.meshgrid(axis,axis[::-1]),axis=-1).reshape(-1,2)
    bins = np.ceil(np.clip(gap(z).reshape(341,341)-1e-12,0,.025)*400).astype(int)
    colors = ['#fae3c9','#facd9f','#fcba88','#ffa375','#f8855a','#ed6c44','#e25439','#cc4429','#b23221','#952219']
    parts.append('<g shape-rendering="crispEdges">')
    for j,row in enumerate(bins):
        idx = np.r_[0,np.flatnonzero(np.diff(row))+1,len(row)]
        for left,right in zip(idx,idx[1:]):
            if row[left]:
                parts.append(f'<path fill="{colors[row[left]-1]}" d="M{left} {j}h{right-left}v1H{left}Z"/>')
    parts.append('</g>')
    grid = np.linspace(-1,1,8).round(5)
    for x in grid:
        for y in grid:
            parts.append(f'<circle cx="{170*(1+x):.3f}" cy="{170*(1-y):.3f}" r="3.2" fill="#1e4561"/>')
    parts.append('''<g font-size="14"><text x="-28" y="5">1</text><text x="-28" y="345">−1</text>
    <text x="-9" y="365">−1</text><text x="335" y="365">1</text><text x="166" y="365">x</text>
    <text x="-30" y="175">y</text></g>
    <g stroke="#0c776c" stroke-width="2" fill="none">
    <circle cx="170" cy="170" r="6"/><path d="M176 170h28"/>
    <circle cx="136" cy=".85" r="6"/><path d="M142 1l24 21h36"/></g>
    <g fill="#0c776c" font-size="15" font-weight="650"><text x="212" y="175">A · origin</text><text x="210" y="27">B · probe</text></g></g>
    <g transform="translate(550,146)">''')
    for val in [0,.005,.01,.015,.02,.025]:
        y = 240-val*9600
        parts.append(f'<path d="M0 {y}h370" stroke="#d4d8dc"/><text x="-12" y="{y+5}" font-size="14" text-anchor="end">{val:.3f}</text>')
    xx = np.linspace(-.35,-.05,601)
    dif = gap(np.c_[xx,np.full_like(xx,.995)])
    coords = ' '.join(f'{u:.2f},{240-v*9600:.2f}' for u,v in zip(np.linspace(0,370,len(xx)),dif))
    parts.append(f'<polyline points="{coords}" fill="none" stroke="#bd452f" stroke-width="3"/>')
    parts.append('''<circle cx="185" cy="6.69" r="5" fill="#0c776c"/>
    <g font-size="14" text-anchor="middle"><text x="0" y="264">−0.35</text><text x="185" y="264">−0.20</text><text x="370" y="264">−0.05</text></g>
    <g font-size="16"><text y="308">A · (0, 0)</text><text x="190" y="308">Both give 0.150068</text>
    <text y="342">B · (−0.2, 0.995)</text><text x="190" y="342">−0.706228 vs −0.681925</text></g>
    </g></svg>''')
    Path('P2/ambiguity.svg').write_text('\n'.join(parts)+'\n')

if __name__=='__main__':
    render()
