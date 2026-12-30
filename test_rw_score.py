import contextlib
import io
import json
from itertools import islice
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from rw_audit import audit
from rw_controls import read_prompt
from rw_design import panel, paired, primary, GROUPS, panel_case
from rw_score import exact, perturb, replay
from test_rw_audit import fake_run

class NewExperimentTests(unittest.TestCase):
    def test_roundtrip(self):
        for design in (primary, panel, paired):
            for spec,text,w,x,y in islice(design(78190), 20):
                px,py=read_prompt(text)
                np.testing.assert_array_equal(px,x)
                np.testing.assert_array_equal(py,y)
        for group in ('low','prev','sol'):
            self.assertEqual(panel_case(123,1,group)[1],panel_case(123,1,'grid')[1])

    def test_change(self):
        a,b=[panel_case(212,1,g)[2] for g in ('grid','perturb')]
        def submit(w):
            v=w.copy()
            u=v[:-1].reshape(3,4)
            u[:,:3]*=3
            u[:,3]/=3
            u[:]=u[::-1]
            return {'w':w,'v':v,'index':1}
        self.assertTrue(perturb(submit(a),submit(b))['hit'])
        item=submit(b)
        item['v']=None
        self.assertFalse(perturb(submit(a),item)['hit'])

    def test_mcnemar(self):
        self.assertEqual(exact(0,0),1)
        self.assertEqual(exact(6,0),.03125)
        self.assertEqual(exact(3,4),1)

    def test_report_and_audit(self):
        seed=164237
        generators=dict(main=lambda s:islice(primary(s),1),
                        panel=lambda s:(panel_case(s,1,g) for g in GROUPS),
                        rank=lambda s:islice(paired(s),2))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            fake_run(root,GROUPS)
            fits={t['prompt_digest']:{'dummy':None} for design in generators.values()
                  for t,*_ in design(seed)}
            (root/'fits.json').write_text(json.dumps(fits))
            with patch('rw_score.DESIGNS',generators), contextlib.redirect_stdout(io.StringIO()):
                replay(root)
            self.assertEqual(audit(root)['scored'],18)
