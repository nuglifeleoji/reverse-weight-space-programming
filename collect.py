"""Optional one-request-per-case collector for a compatible chat completions endpoint.

Never runs generated code. No API connection is needed to replay an experiment.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import urllib.request
from urllib.parse import urlsplit
from experiment import digest

def collect(folder, model, send, effort=None):
    prompts = json.loads((folder/'manifest.json').read_text())['prompts']
    logs = folder/'requests'
    logs.mkdir(exist_ok=True)
    for case,expected in sorted(prompts.items(),key=lambda item:(item[0][0]!='R',item[0])):
        if not case[0] in 'RG' or not case[1:].isdigit():
            raise ValueError('bad case id')
        answer = folder/'answers'/f'{case}.json'
        journal = logs/f'{case}.json'
        if journal.exists() or answer.exists():
            continue
        prompt = (folder/'prompts'/f'{case}.txt').read_text()
        if digest(prompt)!=expected:
            raise ValueError('changed prompt '+case)
        request = dict(model=model,messages=[dict(role='user',content=prompt)],
                       tool_choice='none',n=1)
        if effort:
            request['reasoning_effort'] = effort
        log = dict(started=datetime.now(timezone.utc).isoformat(),request=request,status='pending')
        with journal.open('x') as f:
            json.dump(log,f)
        start = time.monotonic()
        try:
            result = send(request)
            log.update(model_returned=result.get('model'),usage=result.get('usage'),id=result.get('id'))
            choice, = result['choices']
            msg = choice['message']
            log['finish_reason'] = choice.get('finish_reason')
            if msg.get('tool_calls') or msg.get('function_call') or choice.get('finish_reason')!='stop':
                log['status'] = 'rejected'
            else:
                with answer.open('x') as f:
                    f.write(msg['content'])
                log['status'] = 'received'
        except Exception as e:
            log.update(status='error',error=type(e).__name__,http=getattr(e,'code',None))
        finally:
            log['elapsed_seconds'] = time.monotonic()-start
            journal.write_text(json.dumps(log,indent=2)+'\n')
        print(case,log['status'],flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--url',required=True,help='Full HTTPS chat completions endpoint')
    parser.add_argument('--model',required=True)
    parser.add_argument('--effort')
    args = parser.parse_args()
    if urlsplit(args.url).scheme!='https':
        parser.error('HTTPS required')
    headers = {'Content-Type':'application/json','Authorization':'Bearer '+os.environ['BENCH_API_KEY']}
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    def send(payload):
        req = urllib.request.Request(args.url,json.dumps(payload).encode(),headers)
        with opener.open(req,timeout=1200) as response:
            return json.load(response)
    collect(args.folder,args.model,send,args.effort)
