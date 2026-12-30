"""Dispatch never-started tasks with a shared concurrency ceiling after cooldown."""
import concurrent.futures as cf
import json
import os
from pathlib import Path
import subprocess
import time

from rw_collect import CMD, now, submit, write

def schedule(folders, limit):
    env={k:v for k,v in os.environ.items() if not k.startswith(('OPENROUTER_','OPENAI_API_KEY','BENCH_API_KEY','CODEX_API_KEY'))}
    auth=subprocess.run(['codex','login','status'],env=env,capture_output=True,text=True,check=True)
    if 'Logged in using ChatGPT' not in auth.stdout+auth.stderr:
        raise RuntimeError('ChatGPT login required')
    queue=[]
    draining=[]
    for folder in folders:
        skip=set()
        cfgpath=folder/'cli.json'
        if cfgpath.exists():
            cfg=json.loads(cfgpath.read_text())
            if not cfg.get('finished') and '*' not in cfg.get('stops',[]):
                # The initial runner drains in-flight cases after the first service limit.
                logs=[json.loads(p.read_text()) for p in (folder/'logs').glob('*.json')]
                if not any(j['status'] in ('auth','quota','rate') for j in logs):
                    draining.append(folder)
                    continue
            skip=set(cfg.get('stops',[]))
        else:
            write(cfgpath,dict(cli=subprocess.check_output(['codex','--version'],text=True).strip(),
                               command_template=CMD,auth='ChatGPT',workers=limit,started=now()))
        for t in json.loads((folder/'manifest.json').read_text())['cases']:
            if t['model'] not in skip and not (folder/'logs'/(t['case']+'.json')).exists():
                queue.append((folder,t))
    pending={}
    backoff=0
    stops=set()
    with cf.ThreadPoolExecutor(max_workers=limit) as pool:
        while queue or pending or draining:
            for folder in list(draining):
                cfg=json.loads((folder/'cli.json').read_text())
                if 'finished' not in cfg:
                    continue
                draining.remove(folder)
                tasks=json.loads((folder/'manifest.json').read_text())['cases']
                queue[:0]=[(folder,t) for t in tasks if not (folder/'logs'/(t['case']+'.json')).exists()]
            if draining and not (queue or pending):
                time.sleep(5)
            for job in list(pending):
                if not job.done():
                    continue
                folder,t=pending.pop(job)
                status=job.result()
                if status in ('auth','quota'):
                    queue.clear()
                if status=='unsupported':
                    stops.add(t['model'])
                if status in ('rate','transport'):
                    limit=max(4,limit-3)
                    backoff=time.monotonic()+70
                    print('cooldown, concurrency',limit,flush=True)
            if queue and time.monotonic()>=backoff:
                # Read only scheduling state, ignoring answer contents.
                slots=limit-int(bool(draining))
                for folder in folders:
                    for p in (folder/'logs').glob('*.json'):
                        if '"status": "pending"' in p.read_text():
                            slots-=1
                while slots>0 and queue:
                    folder,t=queue.pop(0)
                    if t['model'] in stops:
                        continue
                    pending[pool.submit(submit,folder,t,env)]=folder,t
                    slots-=1
                    time.sleep(2)
            if queue or pending:
                time.sleep(4)

if __name__=='__main__':
    import sys
    schedule([Path(x) for x in sys.argv[2:]],int(sys.argv[1]))
