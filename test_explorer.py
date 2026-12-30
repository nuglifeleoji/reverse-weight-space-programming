"""Offline viewer tests. The JS runtime checks run when Node is on PATH."""
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from build_explorer import build


def sample_rows():
    w = [1., 0., 0., 1.] * 3 + [0.]
    row = dict(case='A01', group='rank_a', activation='relu', width=3, w=w, v=w,
               passed=True, close=True, prompt='</sCrIpT><script>unexpected()</script>',
               answer=json.dumps(w), x=[[0., 0.], [-1., 1.]], iid_r2=.99999)
    return [row, dict(row, case='A02', status='missing', v=None, answer=None,
                     passed=False, close=False), dict(row, case='B01', group='rank_b',
                     v=[-.75 if x == 1 else x for x in w], close=False, rel_error=.23)]


def generate(folder, rows):
    (folder / 'results.json').write_text(json.dumps(rows), encoding='utf-8')
    return build(folder).read_text(encoding='utf-8')


class OfflineExplorer(unittest.TestCase):
    def test_roundtrip(self):
        rows = sample_rows()
        with tempfile.TemporaryDirectory() as d:
            html = generate(Path(d), rows)
        self.assertNotIn('__RWSP_DATA__', html)
        self.assertNotIn('<script>unexpected()', html)
        payload = html.split('<script id="data" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(payload), rows)
        self.assertNotIn('https://', html)
        self.assertNotIn('http://', html)

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as d:
            for rows in [[], {}, [{'group': 'x'}], [dict(sample_rows()[0], seconds=math.nan)]]:
                with self.assertRaises(ValueError):
                    generate(Path(d), rows)

    @unittest.skipUnless(shutil.which('node'), 'Optional Node runtime unavailable')
    def test_js_numerics_and_controls(self):
        rows = sample_rows()
        with tempfile.TemporaryDirectory() as d:
            js = generate(Path(d), rows).split('<script>')[1].split('</script>')[0]
        # Exercise canvas pixel generation, filters and nulls without DOM dependencies.
        harness = r"""
const assert = require('node:assert/strict');
const context = new Proxy({
  createImageData: (w,h)=>({data:new Uint8ClampedArray(4*w*h)})
}, {get: (o,k)=>o[k] || (()=>{})});
class Element {
  constructor(){this.textContent='';this.value='';this.style={};this.dataset={};this.children=[]}
  append(...v){this.children.push(...v)}
  replaceChildren(...v){this.children=v}
  setAttribute(){}
  getBoundingClientRect(){return {top:0,bottom:200,left:0,right:200,width:200,height:200}}
  getContext(){return context}
  scrollIntoView(){}
}
const elements = {};
const document = {
  getElementById: k=>elements[k]||(elements[k]=new Element()),
  createElement: k=>new Element()
};
"""
        harness += "document.getElementById('data').textContent=" + json.dumps(json.dumps(rows)) + ";"
        cdf = [[x, math.erfc(-x/math.sqrt(2))/2] for x in (-30,-9,-5,-3,-2.9,-1,0,1.3,3,6,9)]
        checks = 'for(const [x,p] of ' + json.dumps(cdf) + ') assert(Math.abs(normalCDF(x)-p)<3e-15);'
        checks += """
assert.strictEqual(current.case,'A01');
assert.deepEqual([...groups.keys()],['rank_a','rank_b']);
assert.strictEqual($('errorVal').textContent,'0');
assert.strictEqual($('prompt').textContent,rows[0].prompt);
assert(Math.abs(wilson(6,6)[0]-.6096657)<1e-6);
assert.strictEqual(activations.leaky(-2),-.2);
assert.strictEqual(activations.tanh(0),0);
assert.strictEqual(activations.sigmoid(0),.5);
assert.strictEqual(activations.silu(0),0);
assert(Math.abs(activations.gelu(1)-.84134474606854)<1e-13);
$('next').onclick();
assert.strictEqual(current.case,'A02');
assert.strictEqual($('errorVal').textContent,'—');
$('jumpMismatch').onclick();
assert.strictEqual(current.case,'B01');
assert.strictEqual($('verdict').className,'verdict diff');
$('outer').checked=true;$('outer').onchange();
assert.strictEqual(size,2);
$('pair').onclick();assert.strictEqual(current.case,'A01');
$('search').value='missing';$('search').oninput();assert.strictEqual($('detail').hidden,true);
"""
        subprocess.run(['node', '-'], input=harness+js+checks, text=True, check=True,
                       capture_output=True, timeout=30)
