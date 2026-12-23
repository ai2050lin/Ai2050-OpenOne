"""Verify historical and current sources, both UIs separately, and seal P4565 on disk."""
from p4565_base import *
def verify():
    check_write(D,2**20)
    old=sources()
    for name,h in old['code'].items():
        p=(D/'prior' if name.startswith('frontend/')else ROOT)/name
        check(p,h)
    print(clock(),'P4563 artifacts and prior UI verified',flush=True)
    src=ROOT/'tests/gpt5'
    for stage in ('local','predict','sensitivity/predict','mass','balance','paired'):
        root=D/stage
        idx=jsonread(root/'index.json')
        need(idx['state']=='completed',stage)
        for name,h in idx['files'].items():check(root/name,h)
        if stage=='local':
            check(D/'plan.json',idx['plan']);check(D/'contrasts.json',idx['contrasts'])
        elif (root/'design.json').exists():
            design=jsonread(root/'design.json')
            check(src/('p4565_'+stage+'.py'),design.get('script',design.get('code')))
    for name in ['plan.json','predict/plan.json','sensitivity/predict/plan.json']:
        plan=jsonread(D/name)
        need(plan['source']==BASE,name)
        for fname,h in plan['code'].items():check(src/fname,h)
    d=D/'sensitivity';idx=jsonread(d/'index.json')
    check(d/'revision.json',idx['revision']);check(d/'predict/index.json',idx['result'])
    rev=jsonread(d/'revision.json')
    check(D/'predict/index.json',rev['original']);check(src/'p4565_sensitivity.py',rev['code'])
    for base in (D/'predict',d/'predict'):
        pred=jsonread(base/'scores.json')
        with(base/'held.csv').open(encoding='utf8')as fp:rows=list(csv.DictReader(fp))
        for task in ('BC','dose'):
            y=[v for v in rows if v['target']==task]
            need(len(y)==pred[task]['n']==(334 if task=='BC'else 332),'owners')
            need(len(set(v['code']for v in y))==len(y),'duplicates')
            need(len(set((v['family'],v['fold'])for v in y))==len(set(v['family']for v in y))==51,'fold')
            for method,score in pred[task]['scores'].items():
                mse=sum((float(v[method])-float(v['truth']))**2 for v in y)/len(y)
                need(abs(mse-score['mse'])<1e-10,method)
    g=jsonread(OUT/'groups.json')
    need(g['snapshot']==old['model']and g['source']==BASE and g['tokenizer']==old['tokenizer'],'provenance')
    check(D/'plan.json',g['plan'])
    need(len(g['groups'])==15 and len(g['slices'])==563 and g['matchedChecks']==560,'grid')
    need(g['groups']==jsonread(D/'contrasts.json'),'groups')
    seen=0;maxerr=0.
    with (OUT/'tiles.bin').open('rb') as stream:
        for key,(o,l,h,stats)in g['slices'].items():
            m,p,b=key.split('-')
            need(stream.tell()==o,'offset')
            buf=stream.read(l)
            need(hashlib.sha256(buf).hexdigest()==h,key)
            x=np.frombuffer(buf,'<f4').reshape(15,2,g['modes'][m])
            need(np.isfinite(x).all()and x.min()>=0,key)
            for j,(n,clusters,a,b,diff,*_)in enumerate(stats):
                test=g['groups'][j]
                need(n==len(g['availability'][m+p+test['key']]),'eligibility')
                if n:
                    sums=x[j].sum(1,dtype=float)
                    err=max(abs(sums[0]-a),abs(sums[1]-b),abs(sums[0]-sums[1]-diff))
                    maxerr=max(maxerr,err)
                    need(err<2e-6,'delta')
                    seen+=1
                else:need(a is b is diff is None,'missing value')
        need(stream.tell()==g['bytes']and not stream.read(1),'size')
    client=D/'client';smoke=jsonread(client/'smoke.json')
    need(not smoke['errors']and all(smoke[k]for k in ('retry','drill','refresh'))and smoke['overflow']==0 and smoke['blocked']==403,'smoke')
    for name in ['alias','route','groups','unit','heads','pair']:need((client/(name+'.png')).stat().st_size>30000,name)
    f=ROOT/'frontend'
    paths=list(src.glob('p4565_*.*'))+list((f/'src/components/v8/colorAtlas').glob('*'))
    paths.extend(ROOT/name for name in old['code'] if name.startswith('frontend/')and '/colorAtlas/'not in name)
    paths.extend(p for p in D.rglob('*') if p.is_file()and p!=D/'final.json')
    result=dict(phase=4565,state='offline self-check only',previous=BASE,observed=seen,total=8445,maxerr=maxerr,
        provenance='P4563 frozen UI in prior/ and data at original paths. Current UI in frontend/. No server or new model runs.',
        files={p.relative_to(ROOT).as_posix():sha(p)for p in sorted(paths)})
    target=D/'final.json'
    if sys.argv[-1]=='local':
        with target.open('x',encoding='utf8')as fp:json.dump(result,fp,sort_keys=True,indent=2)
    else:need(sys.argv[-1]=='verify'and result==jsonread(target),'final manifest')
    print(clock(),len(paths),seen,maxerr,'OK',sha(target))
if __name__=='__main__':verify()
