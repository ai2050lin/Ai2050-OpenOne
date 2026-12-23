"""Check the complete offline chain, then seal or verify the local manifest."""
from pathlib import Path
import json,sys,hashlib
R=Path(__file__).resolve().parents[2];D=R/'tests/gpt5/result/p4563'
def read(f):return json.loads(f.read_text('utf8'))
def digest(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def require(test,x):
    if not test:raise ValueError(x)
def check():
    stages='material capture view window dose measure audit columns'.split()
    success={};version=None
    for tag in stages:
        root=D/tag;local=root/'local';p=read(root/'offline_plan.json');i=read(local/'index.json')
        require(p['phase']==4563 and p['stage']==tag and i['state']=='completed',tag)
        require(i['plan']==digest(root/'offline_plan.json') and p['offline']and not p['receipt'],tag)
        if version is None:version=p['snapshot']
        require(p['snapshot']==version,tag)
        for name,h in p['code'].items():require(digest(R/'tests/gpt5'/name)==h,name)
        for name,h in p['dependencies'].items():require(success[name]==h,name)
        for name,h in i['files'].items():require(digest(local/name)==h,name)
        success[tag]=digest(local/'index.json')
        print(tag,success[tag][:10],flush=True)
    client=D/'client';smoke=read(client/'smoke.json')
    require(smoke['retry'] and smoke['paths']==15 and not smoke['errors'] and smoke['overflow']==0,'browser')
    for p in ['weighted','query','gate','route','paths','name','difference']:
        require((client/(p+'.png')).stat().st_size>30000,p)
    f=R/'frontend'
    paths=[*(R/'tests/gpt5').glob('p4563_*.*'),*(f/'src/components/v8/colorAtlas').glob('*'),*client.glob('*')]
    paths.extend(f/x for x in ['src/components/v8/AssocWorkbench.jsx','src/components/app/workbenchUtil.js','electron/main.js','electron/preload.js','electron/colorAtlas.cjs','vite.config.mjs'])
    plan=dict(phase=4563,offline=True,status='local self-check only',success=success,model=version['model_snapshot'],tokenizer=version['tokenizer_sha256'],code={p.relative_to(R).as_posix():digest(p) for p in sorted(paths)})
    target=D/'final.json'
    if sys.argv[-1]=='local':
        with target.open('x',encoding='utf8')as out:json.dump(plan,out,indent=2,sort_keys=True)
    else:require(sys.argv[-1]=='verify'and read(target)==plan,'final')
    print('OK',digest(target))
if __name__=='__main__':check()
