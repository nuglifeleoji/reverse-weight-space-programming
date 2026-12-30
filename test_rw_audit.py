"""Generate temporary fixtures only. No live run data is loaded."""
from itertools import islice
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from experiment import digest, tests as held_out
from rw_audit import audit, valid_vector
from rw_design import freeze, primary, paired, panel_case, GROUPS
from rw_metrics import evaluate


def fake_run(root, groups=('grid',)):
    rows = []
    seed = 164237
    for block, gen in [('main',lambda s:islice(primary(s),1)),
                       ('panel',lambda s:(panel_case(s,1,g) for g in groups)),
                       ('rank',lambda s:islice(paired(s),2))]:
        folder = root/block
        freeze(folder, seed, gen)
        (folder/'seed.txt').write_text(str(seed))
        for spec, prompt, w, x, y in gen(seed):
            key = spec['case']
            v = w.copy()
            v[2] += .005
            v = np.r_[v[:-1].reshape(-1,4)[::-1].ravel(),v[-1]]
            if spec['activation'] in ('tanh','sigmoid'):
                if spec['activation']=='sigmoid':
                    v[-1] += v[3]
                v[:4] *= -1
            if spec['activation'] in ('relu','leaky'):
                v[:3] *= 3
                v[3] /= 3
            answer = json.dumps(v.tolist())
            (folder/'answers'/(key+'.json')).write_text(answer)
            events = [dict(type='thread.started'),dict(type='turn.started'),
                      dict(type='item.completed',item='error',severity='warning',phase=None),
                      dict(type='item.completed',item='agent_message',phase='final_answer'),
                      dict(type='turn.completed',usage={'reasoning_output_tokens':17})]
            log = dict(spec,status='received',seconds=3.,events=events,exit_code=0,
                       answer_digest=digest(answer))
            (folder/'logs'/(key+'.json')).write_text(json.dumps(log))
            metrics = evaluate(w,v,x,y,*held_out(seed,spec['index']),spec['activation'])
            rows.append(dict(spec,block=block,status='ok',prompt=prompt,answer=answer,w=w.tolist(),
                             v=v.tolist(),x=x.tolist(),y=y.tolist(),reasoning_tokens=17,
                             seconds=3.,**metrics))
    (root/'results.json').write_text(json.dumps(rows))
    return rows


class TestIndependentAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_synthetic_replay(self):
        rows = fake_run(self.root, GROUPS)
        summary = audit(self.root)
        self.assertEqual(summary['single_turn_logs'], len(rows))
        self.assertEqual(summary['scored'], len(rows))
        self.assertFalse(summary['flagged_failed_logs'])

    def test_unexpected_and_duplicate_events(self):
        fake_run(self.root)
        f = self.root/'main/logs/R001.json'
        log = json.loads(f.read_text())
        for event in [log['events'][-2], dict(type='item.completed',item='command_execution',phase=None),
                      dict(type='item.started',item='mcp_tool_call'),dict(type='unknown')]:
            data = dict(log,events=log['events'][:3]+[event]+log['events'][3:])
            f.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'CLI events'):
                audit(self.root)

    def test_tampering(self):
        rows = fake_run(self.root)
        for k in ['iid_rmse','iid_r2','ood_r2','rel_error','rank','gate']:
            rows[0][k] += .1
            (self.root/'results.json').write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, k):
                audit(self.root)
            rows[0][k] -= .1
        (self.root/'results.json').write_text(json.dumps(rows))
        for path, match in [('main/answers/R001.json','answer digest'),
                            ('main/prompts/R001.txt','prompt digest'),
                            ('main/seed.txt','seed commitment')]:
            p = self.root/path
            original = p.read_text()
            p.write_text(original+'0')
            with self.assertRaisesRegex(ValueError, match):
                audit(self.root)
            p.write_text(original)

    def test_rejected_and_skipped(self):
        rows = fake_run(self.root)
        for i in [0,1]:
            row = rows[i]
            row.update(status='timeout',answer=None,v=None,close=False,passed=False,
                       iid_rmse=None,iid_r2=None,ood_r2=None,gate=None,rel_error=None)
            folder = self.root/row['block']
            name = row['case']+'.json'
            (folder/'answers'/name).unlink()
            log = folder/'logs'/name
            if i==1:
                log.unlink()
            else:
                log.write_text(json.dumps(dict(json.loads(log.read_text()),status='timeout',events=[])))
        (self.root/'results.json').write_text(json.dumps(rows))
        summary = audit(self.root)
        self.assertEqual(summary['scored'],2)
        self.assertEqual(summary['unlogged'],1)
        self.assertEqual(summary['unsuccessful_logs'],1)

    def test_invalid_vectors(self):
        for text in ['[NaN]', '[true]', '[1e309]', '[1000001]', '["1"]', '[[1]]','[]','{}',None]:
            self.assertIsNone(valid_vector(text,1))
