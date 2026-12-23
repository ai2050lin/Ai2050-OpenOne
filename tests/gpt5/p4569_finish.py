"""Readback of upstream artifacts, both CUDA runs and client; no model executions."""
from p4569_gpu import *
from p4569_transfer import TAGS
from collections import Counter
def verify():
    check_write(U,4*2**20)
    check(LAST/'final.json',PRIOR)
    for key,h in jsonread(LAST/'final.json')['files'].items():
        check((U/'prior' if key.startswith('frontend/')else ROOT)/key,h)
    print(clock(),'P4566 incl. original UI OK',flush=True)
    check(B/'final.json',b.PREV)
    for key,h in jsonread(P/'p4568/audit.json')['sources'].items():check(ROOT/key,h)
    for stage in ('kernel','early','retrieve'):
        r=B/stage/'local'
        check(r/'index.json',jsonread(B/'final.json')['success'][stage])
        for f,h in jsonread(r/'index.json')['files'].items():check(r/f,h)
    check(P/'p4561/final.json',V61)
    check(P/'p4561/heads/local/index.json',jsonread(P/'p4561/final.json')['success']['heads'])
    for f,h in jsonread(P/'p4561/heads/local/index.json')['files'].items():check(P/'p4561/heads/local'/f,h)
    for label in ('view','capture'):
        r=OLD/label/'local'
        check(OLD/'final.json',BASE)
        check(r/'index.json',jsonread(OLD/'final.json')['success'][label])
        for f,h in jsonread(r/'index.json')['files'].items():
            if f in ['route.npy','embedding.npy'] or any(f==k+str(l)+'.npy'for k in ['gate','hs','z']for l in range(20)):
                check(r/f,h)
    print(clock(),'P4560/61/63/68 dependencies OK',flush=True)
    for stage in ('clock1','clock2','rescue1'):
        r=U/stage/'local'
        idx=jsonread(r/'index.json')
        check(r.parent/'offline_plan.json',idx['plan'])
        p=jsonread(r.parent/'offline_plan.json')
        need(idx['state']==('failed' if stage=='clock1' else 'completed'),'state')
        need(p['offline']and not p['receipt']and p['phase']==4569 and p['snapshot']==jsonread(B/'early/offline_plan.json')['snapshot'],'snapshot')
        need(p['design']['arms']==(TAGS if stage=='rescue1' else ARMS),'arms')
        for f,h in p['code'].items():
            check(r.parent/'runner.txt' if stage=='clock1' and f=='p4569_gpu.py' else Path(__file__).with_name(f),h)
        for f,h in idx['files'].items():
            file=r/f
            if stage=='clock1'and f in ['cutZ0.npy','steps0.npy']and not file.exists():
                file=U/'clock2/local'/f
            check(file,h)
        need('shared_MiB='in (r/'output.log').read_text('utf8').splitlines()[-1],'logs')
    for stage in ('reuse','span'):
        r=U/stage
        for f,h in jsonread(r/'index.json').items():check(r/f,h)
        check(Path(__file__).with_name('p4569_'+stage+'.py'),jsonread(r/'plan.json')['script'])
    out=U/'measure'
    idx=jsonread(out/'index.json')
    for f,h in idx['files'].items():check(out/f,h)
    check(Path(__file__).with_name('p4569_analyze.py'),idx['script'])
    check(U/'clock2/local/index.json',idx['source'])
    info=jsonread(out/'identity.json')
    need(sha(out/'identity.json') in (ROOT/'frontend/src/components/v8/colorAtlas/identity.js').read_text('utf8'),'UI version')
    x=np.load(U/'clock2/local/score.npy')[:,:,:11]
    y=np.load(U/'rescue1/local/field.npz')['score'][:,:,:11]
    need(np.array_equal(x[:,[0,1,3]],y[:,:3])and np.array_equal(x[:,:2],b.orig()[:,:2,:11]),'replay')
    gold=np.repeat([a['color']for a in info['owners']],4)
    def count(v):
        best=v.argmax(-1)
        unique=(v==v.max(-1,keepdims=True)).sum(-1)==1
        return (unique&(best==gold[:,None])).sum(0).tolist()
    need(count(x)==[r['correct']for r in info['behavior']],'accuracy')
    r=U/'specificity'
    spec=jsonread(r/'index.json')
    check(Path(__file__).with_name('p4569_evaluate.py'),spec['script'])
    check(r/'transfer.csv',spec['result'])
    check(U/'rescue1/local/index.json',spec['source'])
    need(count(y)==spec['count'],'transfer')
    members,_,_=b.bank()
    for kind in ['strict','pool']:
        xx=[j for j,v in enumerate(info['owners'])if v[kind]]
        sums={}
        for j in xx:sums.setdefault(members[j]['genus'],[]).append(info['owners'][j]['hit'])
        values=np.mean([np.mean(u,axis=(0,1))for u in sums.values()],axis=0)
        need(np.allclose(values,info['panels'][kind],atol=1.e-6),'panel')
    smoke=jsonread(U/'client/smoke.json')
    need(not smoke['errors'] and smoke['blocked']==403 and smoke['overflow']<3 and all(smoke[k]for k in ['retry','refresh','drill']),'client')
    for f in ['span','rescue','route','detail','product']:need((U/'client'/(f+'.png')).stat().st_size>20000,'screenshots')
    front=ROOT/'frontend'
    files=list((ROOT/'tests/gpt5').glob('p4569_*.*'))+list((front/'src/components/v8/colorAtlas').glob('*'))
    files+=[front/n for n in ['electron/colorAtlas.cjs','electron/preload.js','electron/main.js','vite.config.mjs','src/components/v8/AssocWorkbench.jsx','src/components/app/workbenchUtil.js']]
    files+=list(U.rglob('*'))
    return dict(phase=4569,previous=PRIOR,scope='post-hoc historical plants offline',
        files={f.relative_to(ROOT).as_posix():sha(f)for f in files if f.is_file()and f!=U/'final.json'})
if __name__=='__main__':
    result=verify()
    target=U/'final.json'
    if sys.argv[-1]=='local':
        with target.open('x',encoding='utf8')as f:json.dump(result,f,sort_keys=True,indent=2)
    else:need(sys.argv[-1]=='verify'and jsonread(target)==result,'readback')
    print(clock(),sys.argv[-1],len(result['files']),sha(target))
