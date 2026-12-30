"""Fresh Codex CLI subscription run. No API credentials loaded."""
import concurrent.futures
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from experiment import prepare, digest

CMD = ['codex','exec','--ignore-user-config','--ephemeral','--skip-git-repo-check',
       '--sandbox','read-only','--disable','shell_tool','--no-read-memories',
       '--no-subagents','--web-search','disabled','--model','gpt-6.3-astra',
       '--effort','high','--json','-']

def extract(events):
    finals = []
    for e in events:
        if e['type'] in ('thread.started','turn.started','turn.completed'):
            continue
        if e['type'] != 'item.completed':
            return None
        it = e['item']
        if it['type']=='error' and it.get('severity')=='warning':
            continue
        if it['type']=='agent_message' and it.get('phase')=='final_answer':
            finals.append(it['text'])
        else:
            return None
    if len(finals)==1 and sum(e['type']=='turn.started' for e in events)==1 and sum(e['type']=='turn.completed' for e in events)==1 and events[-1]['type']=='turn.completed':
        return finals[0]

def run(folder,case,expected,env):
    p = (folder/'prompts'/f'{case}.txt').read_text()
    if digest(p)!=expected:
        raise ValueError('prompt changed')
    start = time.monotonic()
    log = dict(case=case,prompt_digest=expected,status='rejected')
    with tempfile.TemporaryDirectory() as d:
        try:
            proc = subprocess.run(CMD,input=p,text=True,cwd=d,env=env,capture_output=True,timeout=900)
            events = [json.loads(line) for line in proc.stdout.splitlines()]
            log.update(exit_code=proc.returncode,events=[dict(type=e['type'],
                       item=e.get('item',{}).get('type'),severity=e.get('item',{}).get('severity'),
                       usage=e.get('usage')) for e in events])
            final = extract(events)
            if final is not None and proc.returncode==0:
                (folder/'answers'/f'{case}.json').write_text(final)
                log.update(status='received',answer_digest=digest(final))
        except (ValueError,subprocess.TimeoutExpired) as e:
            log['status']=type(e).__name__
    log['elapsed_seconds']=time.monotonic()-start
    (folder/'logs'/f'{case}.json').write_text(json.dumps(log,indent=2)+'\n')
    print(case,log['status'],flush=True)

if __name__=='__main__':
    env = {k:v for k,v in os.environ.items() if not k.endswith('API_KEY') and not k.startswith('OPENROUTER_')}
    login=subprocess.run(['codex','login','status'],env=env,capture_output=True,text=True,check=True)
    if 'Logged in using ChatGPT' not in login.stdout+login.stderr:
        sys.exit('ChatGPT login required')
    folder = Path(sys.argv[1])
    seed = secrets.randbits(128)
    prepare(folder,3,seed,arms='R',disclose=False)
    (folder/'logs').mkdir()
    cfg=dict(cmd=CMD,auth='ChatGPT',cli=subprocess.check_output(['codex','--version'],text=True).strip())
    (folder/'cli.json').write_text(json.dumps(cfg,indent=2)+'\n')
    cases = json.loads((folder/'manifest.json').read_text())['prompts']
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(run,folder,k,v,env) for k,v in cases.items()]
            for job in jobs:
                job.result()
    finally:
        (folder/'seed.txt').write_text(str(seed)+'\n')
