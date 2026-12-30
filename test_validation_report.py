"""Cross-check the archived P8 results and the two interactive examples."""
from pathlib import Path
import tempfile
import json
import shutil
import subprocess
import unittest
from xml.etree import ElementTree as ET
from build_explorer import build
from rw_report import paired
from rw_score import read_block
from rw_metrics import evaluate
from experiment import tests

class ValidationTests(unittest.TestCase):
    def test_validation(self):
        rows=json.loads(Path('P8/results.json').read_text())
        self.assertEqual(len(rows),24)
        stats=paired(list(zip(rows[:12],rows[12:],strict=True)))
        self.assertEqual(stats['right_only'],10)
        self.assertEqual(stats['left_only'],0)
        self.assertAlmostEqual(stats['p'],.001953125)
        ET.parse('P8/pairs.svg')
        for a,b in zip(rows[:12],rows[12:]):
            self.assertEqual(a['x'][:-1],b['x'][:-1])
            self.assertEqual(a['y'][:-1],b['y'][:-1])
            self.assertEqual(a['w'],b['w'])
            self.assertEqual(a['rank'],9)
            self.assertEqual(b['rank'],10)

    @unittest.skipUnless(shutil.which('node'),'Optional Node runtime unavailable')
    def test_interactive_modules(self):
        rows=[]
        for seed,r in read_block(Path('P6'),'main'):
            r.update(evaluate(r['w'],r['v'],r['x'],r['y'],*tests(seed,r['index']),r['activation']))
            rows.append(r)
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/'results.json').write_text(json.dumps(rows))
            html=build(td,'P8').read_text()
        payload=html.split('<script id="data" type="application/json">')[1].split('</script>')[0]
        harness=Path('test_explorer.py').read_text().split('harness = r"""')[1].split('"""')[0]
        harness+="document.getElementById('data').textContent="+json.dumps(payload)+";"
        js=html.split('<script>')[1].split('</script>')[0]
        checks="""
assert.equal($('tiles').children.length,100);
assert.equal($('headline').textContent,'94 / 100');
$('tiles').children[16].onclick();
assert.equal(current.case,'R017');
$('choices').children[2].onclick();
assert(Number($('live').textContent.split(' = ')[1])<1e-6);
$('choices').children[0].onclick();
assert(Number($('live').textContent.split(' = ')[1])>.1);
assert.equal($('queryPick').children.length,12);
$('pointA').onclick();
assert($('queryValues').textContent.includes('Absolute gap  0.000000'));
$('pointB').onclick();
assert(!$('queryValues').textContent.includes('Absolute gap  0.000000'));
$('queryPick').value='11';$('queryPick').onchange();
$('compareNow').onclick();assert.equal(current.case,'P8-B12');
$('pair').onclick();assert.equal(current.case,'P8-A12');
"""
        subprocess.run(['node','-'],input=harness+js+checks,text=True,check=True,timeout=30)
