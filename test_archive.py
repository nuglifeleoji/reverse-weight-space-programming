"""Cross-check the archived trials without re-training any baseline."""
import csv
import json
import unittest
from pathlib import Path
import numpy as np
from audit import forward, read_rows
from experiment import tests, verify

class ArchiveChecks(unittest.TestCase):
    def test_scored_answers(self):
        for run in ('P1','P2','P3','P5'):
            folder = Path(run)
            seed,n = verify(folder)
            weights = json.loads((folder/'weights.json').read_text())
            with (folder/'scores.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['method']=='model']
            self.assertEqual(len(rows),n*(2 if run=='P1' else 1))
            self.assertEqual(set(weights),{r['case'] for r in rows})
            for r in rows:
                k = r['case']
                w = weights[k]['target']
                v = json.loads((folder/'answers'/f'{k}.json').read_text())
                self.assertEqual(len(w),len(v))
                x,y = read_rows(folder/'prompts'/f'{k}.txt')
                iid,_ = tests(seed,int(k[1:]))
                truth = np.array(forward(w,iid.tolist()))
                errors = truth-forward(v,iid.tolist())
                mse = np.mean(errors**2)
                design = np.c_[x,np.ones(len(x))]
                coef = np.linalg.pinv(design) @ y
                affine = np.c_[iid,np.ones(len(iid))] @ coef
                affine_mse = np.mean((truth-affine)**2)
                self.assertAlmostEqual(mse**.5,float(r['iid_rmse']),places=12)
                self.assertEqual(r['passed']=='True',mse<=min(.01*np.var(truth),.1*affine_mse))

    def test_witness(self):
        d = json.loads(Path('P2/witness.json').read_text())
        x,y = read_rows(Path('P2/prompts/G02.txt'))
        for key in ('teacher','alternate'):
            w = d[key]
            np.testing.assert_array_equal(np.round(forward(w,x.tolist()),6),y)
            for a,b,h,c in np.reshape(w[:-1],(6,4)):
                self.assertAlmostEqual(a*a+b*b,1)
                self.assertLessEqual(abs(h),.45)
                self.assertTrue(.5<=abs(c)<=1.6)
        gap = lambda q: abs(forward(d['teacher'],[q])[0]-forward(d['alternate'],[q])[0])
        self.assertLess(gap((0,0)),1e-12)
        self.assertGreater(gap((-.2,.995)),.024)

    def test_effort_pairing(self):
        for p in Path('P3/prompts').iterdir():
            self.assertEqual(p.read_bytes(),Path('P1/prompts',p.name).read_bytes())

    def test_extra_observations(self):
        seed,_ = verify(Path('P2'))
        w = json.loads(Path('P2/witness.json').read_text())['teacher']
        iid,_ = tests(seed,2)
        truth = np.array(forward(w,iid.tolist()))
        with open('P4/scores.csv') as f:
            rows = {r['case']:r for r in csv.DictReader(f)}
        for key,q in [('A',[0,0]),('B',[-.2,.995])]:
            v = json.loads(Path(f'P4/answers/{key}.json').read_text())
            self.assertEqual(len(v),25)
            err = truth-forward(v,iid.tolist())
            self.assertAlmostEqual(np.mean(err**2)**.5,float(rows[key]['iid_rmse']),places=12)
            gap = abs(forward(v,[q])[0]-forward(w,[q])[0])
            self.assertAlmostEqual(gap,float(rows[key]['query_abs_error']),places=12)
