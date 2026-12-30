"""Offline checks for the exploratory multi-output benchmark, using synthetic data."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiment import digest
from rw_design import freeze
import wide


class WideChecks(unittest.TestCase):
    def setUp(self):
        self.seed = 245126
        self.tasks = list(wide.design(self.seed))

    def test_prompts(self):
        names = {t[0]['case'] for t in self.tasks}
        self.assertEqual(len(names), 8)
        for t, text, w, x, y in self.tasks:
            d,m,k = shape = wide.ARCH[t['group']]
            self.assertEqual(len(w), 58 if d == 4 else 212)
            encoded = np.array([s.split() for s in text.splitlines()[1:]], int)
            self.assertEqual(encoded.shape, (64, d+k))
            np.testing.assert_array_equal(x, encoded[:, :d]/1e5)
            np.testing.assert_array_equal(y, encoded[:, d:]/1e6)
            # Directly interpret the flat vector in the order given to solvers.
            expected = []
            for point in x:
                outputs = list(w[-k:])
                for i in range(m):
                    start = i*(d+1+k)
                    unit = w[start:start+d+1+k]
                    value = max(0., sum(a*b for a,b in zip(point,unit))+unit[d])
                    outputs = [z+c*value for z,c in zip(outputs, unit[-k:])]
                expected.append(outputs)
            np.testing.assert_array_equal(y, np.round(expected, 6))
            iid, outer = wide.held_out(self.seed, t['index'], shape, 512)
            self.assertTrue((abs(iid) <= 1).all())
            self.assertTrue((abs(outer) <= 2).all() and (abs(outer)>1).any(axis=1).all())

    def test_symmetry(self):
        for t, _, w, x, _ in self.tasks[:2]:
            d,m,k = shape = wide.ARCH[t['group']]
            v = w.copy()
            u = v[:-k].reshape(m, -1)
            u[:] = u[::-1]
            u[0, :d+1] *= 3
            u[0, d+1:] /= 3
            np.testing.assert_allclose(wide.predict(w,x,shape), wide.predict(v,x,shape), atol=1e-13)
            gate, error = wide.alignment(w, v, x, shape)
            self.assertEqual(gate, 1)
            self.assertLess(error, 1e-13)
            v[-1] += .3
            self.assertGreater(wide.alignment(w, v, x, shape)[1], .01)
            _, dof = wide.local_rank(w, x, shape)
            self.assertEqual(dof, len(w)-m)

    def test_pooled_r2(self):
        y = np.array([[10., 0.], [12., 4.]])
        pred = y + np.array([[1., 1.], [0., 0.]])
        self.assertAlmostEqual(wide.r2(y, pred), 1-2/10)
        self.assertAlmostEqual(wide.r2(y, np.tile(y.mean(axis=0), (2,1))), 0.)
        self.assertIsNone(wide.r2(np.ones((2,2)), pred))

    def test_adam_grad(self):
        r = np.random.default_rng(625)
        for t, _, _, x, y in self.tasks[:2]:
            shape = wide.ARCH[t['group']]
            ws = np.stack([wide.draw(r, shape), wide.draw(r, shape)])
            loss,g = wide.loss_grad(ws, x, y, shape)
            for i,vector in enumerate(ws):
                def f(v):
                    return np.mean((wide.predict(v, x, shape)-y)**2)
                self.assertAlmostEqual(f(vector), loss[i])
                for j, step in enumerate(np.eye(len(vector))*1e-6):
                    self.assertAlmostEqual(g[i, j], (f(vector+step)-f(vector-step))/2e-6, places=6)
            initial = wide.adam(x, y, np.random.default_rng(7), shape, steps=1)
            fit = wide.adam(x, y, np.random.default_rng(7), shape, steps=50)
            self.assertLess(f(fit), f(initial))

    def record(self, folder, index, mode):
        t,_,w,_,_ = self.tasks[index]
        key = t['case']
        path = folder / 'logs' / f'{key}.json'
        answer = folder / 'answers' / f'{key}.json'
        log = dict(**t, status=mode, seconds=900, events=[])
        if mode in ('received','invalid'):
            events = [dict(type='thread.started'), dict(type='turn.started'),
                      dict(type='item.completed', item='agent_message', phase='final_answer'),
                      dict(type='turn.completed', usage=dict(reasoning_output_tokens=17))]
            text = json.dumps(w.tolist()) if mode == 'received' else '[true]'
            log.update(status='received', events=events, answer_digest=digest(text), exit_code=0)
            answer.write_text(text)
        path.write_text(json.dumps(log))
        return path, answer

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'toy'
            freeze(folder, self.seed, wide.design)
            (folder/'seed.txt').write_text(str(self.seed))
            self.record(folder, 0, 'received')
            self.record(folder, 1, 'timeout')
            self.record(folder, 2, 'invalid')
            report = wide.replay(folder)
            self.assertIn('|4→8→2|model|1/4|1/4|1/4|', report)
            self.assertIn('|8→16→4|model|0/4|0/4|0/4|', report)
            with (folder/'scores.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            statuses = [r['status'] for r in rows if r['method']=='model']
            self.assertEqual(statuses, ['ok','timeout','invalid']+['unlogged']*5)
            self.assertEqual(rows[0]['rank'], rows[0]['dof'])
            self.assertEqual(float(rows[0]['iid_r2']), 1.)

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'toy'
            freeze(folder, self.seed, wide.design)
            (folder/'seed.txt').write_text(str(self.seed))
            path, answer = self.record(folder, 0, 'received')
            wide.verify(folder)
            log = json.loads(path.read_text())
            log['events'][2]['item'] = 'command_execution'
            path.write_text(json.dumps(log))
            with self.assertRaises(ValueError):
                wide.verify(folder)
            self.record(folder, 0, 'received')
            answer.write_text('[]')
            with self.assertRaises(ValueError):
                wide.verify(folder)
            self.record(folder, 0, 'received')
            (folder/'seed.txt').write_text('0')
            with self.assertRaises(ValueError):
                wide.verify(folder)
            (folder/'seed.txt').write_text(str(self.seed))
            next((folder/'prompts').iterdir()).write_text('tampered')
            with self.assertRaises(ValueError):
                wide.verify(folder)


if __name__ == '__main__':
    unittest.main()
