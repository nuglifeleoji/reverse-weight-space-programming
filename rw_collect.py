"""One subscription turn per manifest entry. No API key fallback or solver retries."""
import concurrent.futures as cf
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from codex_run import CMD, extract
from experiment import digest

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)

def failure(messages):
    text = ' '.join(messages).lower()
    for reason, words in [('quota',('usage limit','quota','out of credits','credit balance')),
                          ('rate',('rate limit','too many requests','429 ')),
                          ('unsupported',('not supported','does not exist','invalid model')),
                          ('auth',('unauthorized','login required','401 ')),
                          ('transport',('stream disconnected','connection refused','failed to connect'))]:
        if any(s in text for s in words):
            return reason
    return 'rejected'

def submit(folder, t, env):
    key=t['case']
    p=(folder/'prompts'/f'{key}.txt').read_text()
    if digest(p)!=t['prompt_digest']:
        raise ValueError('prompt mismatch')
    cmd=CMD.copy()
    cmd[cmd.index('--model')+1]=t['model']
    cmd[cmd.index('--effort')+1]=t['effort']
    path=folder/'logs'/f'{key}.json'
    log=dict(**t,started=now(),status='pending',events=[])
    with path.open('x') as out:
        json.dump(log,out)
    start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as d:
            proc=subprocess.run(cmd,input=p,cwd=d,env=env,capture_output=True,
                                text=True,timeout=900)
        events=[json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        log['exit_code']=proc.returncode
        for e in events:
            item=e.get('item',{})
            log['events'].append(dict(type=e.get('type'),item=item.get('type'),
                severity=item.get('severity'),phase=item.get('phase'),usage=e.get('usage')))
        answer=extract(events)
        if answer is not None and not proc.returncode:
            (folder/'answers'/f'{key}.json').write_text(answer)
            log.update(status='received',answer_digest=digest(answer))
        else:
            errors=[str(e.get('message',e.get('error',e.get('item',{}).get('message','')))) for e in events]
            log['status']=failure(errors+[proc.stderr])
    except subprocess.TimeoutExpired:
        log['status']='timeout'
    except (ValueError,KeyError,TypeError,OSError) as exc:
        log['status']=type(exc).__name__
    log.update(finished=now(),seconds=round(time.monotonic()-start,3))
    write(path,log)
    print(key,log['status'],log['seconds'],flush=True)
    return log['status']

def collect(folder,workers):
    env={k:v for k,v in os.environ.items() if not k.startswith(('OPENROUTER_','OPENAI_API_KEY','BENCH_API_KEY','CODEX_API_KEY'))}
    auth=subprocess.run(['codex','login','status'],env=env,capture_output=True,text=True,check=True)
    if 'Logged in using ChatGPT' not in auth.stdout+auth.stderr:
        sys.exit('Require ChatGPT login')
    config=dict(cli=subprocess.check_output(['codex','--version'],text=True).strip(),
                command_template=CMD,auth='ChatGPT',workers=workers,started=now())
    write(folder/'cli.json',config)
    cases=json.loads((folder/'manifest.json').read_text())['cases']
    todo=iter([t for t in cases if not (folder/'logs'/f"{t['case']}.json").exists()])
    stopped=set()
    errors=0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        running={}
        while True:
            while len(running)<workers and '*' not in stopped:
                t=next(todo,None)
                if t is None:
                    break
                if t['model'] not in stopped:
                    running[pool.submit(submit,folder,t,env)]=t
                    time.sleep(.45)
            if not running:
                break
            for job in cf.wait(running,return_when=cf.FIRST_COMPLETED).done:
                t=running.pop(job)
                status=job.result()
                if status=='unsupported':
                    stopped.add(t['model'])
                if status in ('quota','auth','rate'):
                    stopped.add('*')
                errors = errors+1 if status in ('transport','rejected','OSError','JSONDecodeError') else 0
                if errors>=4:
                    stopped.add('*')
    config.update(finished=now(),stops=sorted(stopped))
    write(folder/'cli.json',config)

if __name__=='__main__':
    collect(Path(sys.argv[1]),int(sys.argv[2]))
