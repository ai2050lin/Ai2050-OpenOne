"""Read-only checks on P4470 plus a new local receipt. Run after the stage-specific verifies."""
import csv,json
import p4470_bridge as mod
from p4470_heads import read,save,file_sha,src,need,b,BASE,np,check_write,HERE,digest
def verify():
    check_write(BASE,2**20)
    prior=BASE/'verification.json'
    need(file_sha(prior)=='6fd6927a5cf92a09ceb539937d8e71b4c2c8bf90b83b4ed98459489022dcc562','chain')
    stages=read(prior)['stages']
    d=mod.D
    pf=read(mod.PF)
    p,q,s=mod.design()
    need(digest(p)==pf['plan_sha256'] and p==read(mod.ROOT/'plan.json') and s==read(d/'selection.json'),'plan')
    stages[mod.ROOT.name]=dict(plan=pf['plan_sha256'],receipt=file_sha(mod.PF),preflight=pf['preflight_id'],
        matches=len(pf['matches']),historical=len(pf['historical_matches']),state='completed',index=file_sha(d/'index.json'),
        bytes=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file()))
    for tag,v in stages.items():
        z=BASE/tag
        ix=z/'local'/'index.json'
        need(file_sha(ix)==v['index'] and file_sha(z/'preflight.json')==v['receipt'] and
             read(ix)['state']==v['state'] and read(ix)['files']==src.inventory(ix.parent),'stage '+tag)
        need(read(ix).get('run_id') is None,'archive')
    rows=q['cases']
    scope=np.load(d/'scope.npy')
    cuts=scope.sum(1).cumsum()-1
    orig=np.array([r['source'] for r in rows])
    parts=np.array([int(r['panel']=='organ') for r in rows])
    for l in range(29):
        hs=np.load(d/f'span{l:02d}.npy',mmap_mode='r')
        prev=np.load(mod.tr.n.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        need(np.array_equal(hs[cuts],prev[orig,parts]),'span '+str(l))
    raw=np.load(d/'scores.npy')
    y=np.array([r['gold'] for r in rows])
    pred=b.color(raw.reshape(-1,16),q).reshape(raw.shape[:2])
    need(np.array_equal(pred[:,0],y),'first')
    table=[json.loads(x) for x in (d/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    need(np.array_equal(pred,[u['first'] for u in table]),'color')
    with (d/'pairs.csv').open(encoding='utf-8-sig') as f:stats=list(csv.DictReader(f))
    need(len(stats)==261,'rows')
    for a in stats:
        idx=[i for i,r in enumerate(rows) if a['panel']==r['panel'] and a['order'] in ['both',r['order']]]
        l=int(a['layer']);k=s['arms'].index('add'+str(l))
        hits=sum(pred[i,k]==y[i^1] for i in idx)
        def change(i,j):
            col=raw[i,:,y[i^1]].astype(float)-raw[i,:,y[i]].astype(float)
            return col[j]-col[0]
        ref=np.array([change(i,3) for i in idx]);test=np.array([change(i,k) for i in idx])
        need(int(a['hit'])==hits and np.isclose(float(a['projection']),test@ref/(ref@ref),rtol=0,atol=1e-10),'readouts')
    obj=dict(code=file_sha(HERE/'p4470_verify_bridge.py'),prior=file_sha(prior),stages=stages,rows=len(stats),
        spans=len(rows),span_tokens=int(cuts[-1])+1,bytes=sum(v['bytes'] for v in stages.values()),local=True)
    output=BASE/'verified_all.json'
    if not output.exists():save(output,obj)
    need(read(output)==obj,'receipt')
    print(obj['bytes'],obj['span_tokens'],file_sha(output))
if __name__=='__main__':verify()
