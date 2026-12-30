import contextlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from experiment import draw, prepare, rng, verify, observations
from score import replay
from plot import render
from audit import audit

class StressChecks(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(d)/'toy'
            prepare(folder,2,133,6,'G',False)
            self.assertFalse((folder/'seed.txt').exists())
            (folder/'seed.txt').write_text('133')
            self.assertEqual(verify(folder),(133,2))
            w = draw(rng(133,1,0),6)
            self.assertEqual(len(w),25)
            (folder/'answers'/'G01.json').write_text(json.dumps(w.tolist()))
            replay(folder)
            audit(folder)
            render(folder)
            ET.parse(folder/'hinges.svg')
            summary = (folder/'summary.md').read_text()
            self.assertIn('|G|model|1|1/2|',summary)
            self.assertNotIn('|R|',summary)
            self.assertNotIn('geometry*',summary)
            self.assertIn('|G01|True|0|1|1|1|1|0|',summary)
            x,y = observations(133,1,'G',6)
            expected = [w[-1]+sum(c*max(0,a*m+b*n+h) for a,b,h,c in w[:-1].reshape(6,4)) for m,n in x]
            np.testing.assert_array_equal(y,np.round(expected,6))
