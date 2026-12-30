"""Generate a fresh study in a new directory. No model calls unless --collect is used."""
import argparse
from pathlib import Path
import secrets
from rw_design import freeze, primary, panel, paired
from rw_queue import schedule
from wide import design

DESIGNS={'main':primary, 'rank':paired, 'panel':panel, 'wide':design}

def create(root, blocks, workers=None):
    root.mkdir()
    seeds={name:secrets.randbits(128) for name in blocks}
    dirs=[]
    for name in blocks:
        folder=root/name
        freeze(folder,seeds[name],DESIGNS[name])
        dirs.append(folder)
    try:
        if workers is not None:
            schedule(dirs,workers)
    finally:
        for folder in dirs:
            with (folder/'seed.txt').open('x') as out:
                out.write(str(seeds[folder.name])+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--blocks',nargs='+',choices=DESIGNS,default=list(DESIGNS))
    p.add_argument('--collect',action='store_true',help='Spend ChatGPT Codex usage on one turn per case')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    if args.workers<1 or len(args.blocks)!=len(set(args.blocks)):
        p.error('Choose positive concurrency and distinct blocks')
    create(args.folder,args.blocks,args.workers if args.collect else None)
