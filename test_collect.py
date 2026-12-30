import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from collect import collect
from experiment import prepare

class CollectorChecks(unittest.TestCase):
    def test_isolation_and_no_retries(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(d)/'toy'
            prepare(folder,2,123)
            seen = []
            def fake(req):
                seen.append(req)
                if len(seen)==2:
                    raise TimeoutError
                msg = dict(content='[0]')
                if len(seen)==3:
                    msg['tool_calls'] = ['oops']
                reason = 'length' if len(seen)==4 else 'stop'
                return dict(choices=[dict(message=msg,finish_reason=reason)])
            for _ in range(2):
                collect(folder,'fake',fake)
            self.assertEqual(len(seen),4)
            self.assertEqual(len(list((folder/'answers').iterdir())),1)
            for req,key in zip(seen,['R01','R02','G01','G02']):
                self.assertEqual(req['messages'],[dict(role='user',content=(folder/'prompts'/f'{key}.txt').read_text())])
                self.assertNotIn('tools',req)
                self.assertEqual(req['tool_choice'],'none')
                self.assertEqual(req['n'],1)
            self.assertEqual(json.loads((folder/'requests'/'R02.json').read_text())['error'],'TimeoutError')
