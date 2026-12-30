import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiment import draw, observations, predict, prepare, prompt, tests, unpack, verify
from score import alignment, adam, loss_grad, parse, score_case, wilson

class Checks(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(59)
        self.w = draw(self.r)
        self.x = self.r.normal(size=(90,2))

    def test_formula(self):
        expected = [self.w[-1]+sum(c*max(0,a*x+b*y+h)
                    for a,b,h,c in unpack(self.w)) for x,y in self.x]
        np.testing.assert_allclose(predict(self.w,self.x),expected)

    def test_symmetry(self):
        v = self.w.copy()
        u = unpack(v)
        u[:] = u[[2,0,1]]
        u[0,:3] *= 7
        u[0,3] /= 7
        np.testing.assert_allclose(predict(v,self.x),predict(self.w,self.x))
        gate,err = alignment(self.w,v,self.x)
        self.assertEqual(gate,1)
        self.assertLess(err,1e-12)
        u[0,:3] *= -1
        self.assertGreater(alignment(self.w,v,self.x)[1],.01)

    def test_prompts(self):
        iid,outer = tests(42,1)
        self.assertTrue((abs(iid)<=1).all())
        self.assertTrue((abs(outer)<=2).all() and (abs(outer)>1).any(1).all())
        for arm in 'RG':
            x,y = observations(42,1,arm)
            lines = prompt(42,1,arm).splitlines()[1:]
            rows = np.array([s.split() for s in lines],float)
            if arm=='R':
                np.testing.assert_array_equal(x,rows[:,:2]/1e5)
                rows = rows[:,2]
            else:
                axis = [-1,-.71429,-.42857,-.14286,.14286,.42857,.71429,1]
                np.testing.assert_array_equal(x,[(a,b) for a in axis for b in axis])
            np.testing.assert_array_equal(y,rows.ravel()/1e6)
            self.assertFalse(set(map(tuple,x)) & set(map(tuple,iid)))

    def test_gradient(self):
        ws = np.stack([self.w,draw(self.r)])
        y = self.r.normal(size=len(self.x))
        loss,g = loss_grad(ws,self.x,y)
        for k,w in enumerate(ws):
            f = lambda v: np.mean((predict(v,self.x)-y)**2)
            self.assertAlmostEqual(f(w),loss[k])
            for j,e in enumerate(np.eye(13)*1e-6):
                self.assertAlmostEqual(g[k,j],(f(w+e)-f(w-e))/2e-6,places=6)

    def test_adam(self):
        x,y = observations(13,1,'R')
        w = adam(x,y,self.r)
        self.assertLess(np.mean((predict(w,x)-y)**2),np.var(y)*.01)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'toy'
            prepare(folder,2,43)
            self.assertEqual(verify(folder),(43,2))
            (folder/'prompts'/'G01.txt').write_text('tampered')
            with self.assertRaises(ValueError):
                verify(folder)
            p = folder/'a'
            self.assertEqual(parse(p)[1],'missing')
            for invalid in ([0]*12,[True]*13,[[1]]*13,[1e7]*13,[float('nan')]*13):
                p.write_text(json.dumps(invalid))
                self.assertIsNone(parse(p)[0])
            p.write_text(json.dumps(self.w.tolist()))
            np.testing.assert_array_equal(parse(p)[0],self.w)

    def test_scoring(self):
        from experiment import rng
        truth = draw(rng(20,1,0))
        rows,_ = score_case(20,1,'G',(truth,'ok'),(None,'missing'))
        by_name = {r['method']:r for r in rows}
        self.assertTrue(by_name['model']['passed'] and by_name['model']['close'])
        self.assertFalse(by_name['shifted']['passed'] or by_name['affine']['passed'])
        self.assertAlmostEqual(wilson(6,6)[0],.6096657,places=6)

if __name__=='__main__':
    unittest.main()
