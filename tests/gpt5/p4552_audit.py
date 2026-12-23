"""Same-host independent reduction of P4552 observations and local lineage."""
from p4552_base import *
from collections import Counter
from p4552_native import ARMS
from p4552_bridge import TAGS
from p4552_heads import KEYS
def table(stage,k):
    with (D/stage/'local'/(k+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def audit():
    prev()
    steps=['native','three','measure','bridge','transfer','null','heads','routes']
    checks=Counter();success={k:verify(k) for k in steps}
    def same(x,y,key):
        require(np.isclose(float(x),float(y),rtol=1e-8,atol=1e-8),str((x,y,key)))
        checks[key]+=1
    for k in steps:
        p=read(D/k/'offline_plan.json')
        require(p['phase']==4552 and p['receipt']is None and not p['environment']['archive'] and all(success[a]==s for a,s in p['dependencies'].items()),'scope')
    main=bench();items=main['items'];n=len(items)
    q=read(D/'three/local/roster.json');extra=q['selected']
    def field(k):return np.load(D/k/'local/field.npz')
    f=field('native');j=field('bridge');h=field('heads')
    for file in (f,j,h):
        for key in file.files:
            a=file[key]
            require(np.isfinite(unpack(a)if a.dtype==np.uint16 else a).all(),key)
    old=np.load(SRC51/'native/local/field.npz')
    require(np.array_equal(f['score'][:,:2],old['score'].reshape(151,8,-1,15)[main['ix']][:,:,[0,2]].reshape(-1,2,15)),'P4551 replay')
    require(np.array_equal(f['h12'],old['terminal'].reshape(151,8,2,-1)[main['ix']][:,:,0].reshape(-1,5120)),'hs12')
    for name in ['score','qk','fp']:require(np.array_equal(f[name][:,[0,1,ARMS.index('H')]],h[name][:,:3]),name)
    names=main['rows'];shared=np.array([names[8*i]['ids'][names[8*i]['pos'][5]]==names[8*i+1]['ids'][names[8*i+1]['pos'][5]] for i in range(n)])
    def member(k,i,v,third):
        eq=v['gold'][0]==v['gold'][1]
        if third:
            c=sum(a.split()[-1]==b.split()[-1]for a,b,_ in v['names'])
            return dict(all=True,same=eq,different=not eq,changed=c==0,both=c==2,one=c==1)[k]
        m=i<80 and shared[i]
        return dict(core=i<80,end=m,endSame=m and eq,endDiff=m and not eq,plain=m and v['plain'],assay=i>=81)[k]
    @lru_cache(None)
    def cut(k,third=False):
        v=extra if third else items
        ix=np.array([i for i,x in enumerate(v)if member(k,i,x,third)])
        g=[v[t]['genus']for t in ix]
        w=np.array([1/g.count(a)if k!='assay'else 1 for a in g])
        return ix,w/w.sum()
    ix,w=cut('end');same(len(ix),72,'terminal')
    b=unpack(f['B0']).reshape(n,2,2,2,6,-1)[ix,0]
    require(np.array_equal(b[:,:,0,2],b[:,:,1,2]),'cut')
    require(np.array_equal(b[:,:,:,5],b[:,:,::-1,1]),'opposite')
    d0=np.sum((b[:,:,:,1]-b[:,:,::-1,1])**2,(1,2,3))
    for row in table('measure','swaps'):
        if row['group']!='end':continue
        idx=['V0','K0','KV0'].index(row['arm'])+3
        change=np.sum((b[:,:,:,idx]-b[:,:,::-1,1])**2,(1,2,3))
        same(row['G'],1-change@w/(d0@w),'KV')
    for l in range(4):
        r=read(D/f'native/local/B{l}.json');mass=f['mass'][l]
        rest=set(range(40))-set(r['H'])
        for x,y in zip(r['H'],r['Hctrl']):
            require(y in rest and sum((mass[:,x]-mass[:,y])**2)<=min(sum((mass[:,x]-mass[:,i])**2)for i in rest)+1e-7,'control');rest.remove(y)
        for name,col,num in [('H','impact',4),('unit','neurons',256),('amp','amplitude',256)]:
            strength=f[col][l].min(0)
            require(len(set(r[name]))==num and min(strength[r[name]])>=np.sort(strength)[-num],'selected')
    for stage,source,keys,scene in [('measure',f,ARMS,''),('transfer',j,TAGS,'alone'),('transfer',j,TAGS,'repeat'),('routes',h,KEYS+['Hctrl'],'')]:
        third=stage=='transfer';v=extra if third else items;count=len(v)
        def fetch(k):
            x=source[scene+dict(score='S',fp='R')[k]if third and k!='qk'else k]
            if stage=='routes':x=np.concatenate([x,f[k][:,[ARMS.index('Hctrl')]]],1)
            return x.astype(float)
        def matches(line):return line.get('scene','')==scene
        by={'color':fetch('score')[...,:11],'fp':fetch('fp')}
        errors={}
        for name,x in by.items():
            y=x.reshape(count,2,4,len(keys),11)
            diff=(y[:,:,0]-y[:,:,1]+y[:,:,2]-y[:,:,3])/2
            diff-=diff.mean(-1,keepdims=True)
            errors[name]=np.sum((diff-diff[:,:,:1])**2,-1)
            g=np.array([e['gold']*2 for e in v])
            ok=(y.argmax(-1)==g[:,None,:,None])&((y==y.max(-1,keepdims=True)).sum(-1)==1)
            for row in table(stage,'counts'):
                if row['read']!=name or not matches(row):continue
                ix,w=cut(row['group'],third);r=int(row['reg']);a=keys.index(row['arm'])
                same(row['correct'],ok[ix,r,:,a].sum(),'correct')
                same(row['all8'],ok[ix,:,:,a].all((1,2)).sum(),'joint')
        if scene!='alone':
            odds=fetch('qk')[...,0].reshape(count,2,4,len(keys),2,8)
            s=(odds*np.array([1,-1,-1,1])[None,None,:,None,None,None]).mean((2,5))
            for b0,name in enumerate(['D','ref']):errors[name]=(s[:,:,:,b0]-s[:,:,:1,b0])**2
            if third:
                for row in table(stage,'select'):
                    ix,w=cut(row['group'],True);r=int(row['reg']);a=keys.index(row['arm']);idx=int(row['head'])
                    same(row['value'],w@(s[ix,r,a,idx]-s[ix,r,a+1,idx]),'odds')
        if stage=='measure':errors['h12']=f['local'].reshape(count,2,2,-1,4)[...,2].astype(float).mean(2)
        for row in table(stage,'effect'):
            if not matches(row):continue
            ix,w=cut(row['group'],third);r=int(row['reg']);a=keys.index(row['arm']);ref=keys.index(row['control'])
            loss=errors[row['read']][ix,r]
            same(row['G'],1-(w@loss[:,a])/(w@loss[:,1]),'gain')
            same(row['gap'],w@(loss[:,ref]-loss[:,a])/(w@loss[:,1]),'contrast')
        if stage=='routes':
            for row in table(stage,'contrast'):
                ix,w=cut(row['group']);loss=errors[row['read']][ix,int(row['reg'])]
                same(row['gap'],w@(loss[:,keys.index(row['b'])]-loss[:,keys.index(row['a'])])/(w@loss[:,1]),'head comparison')
    for rec in read(D/'bridge/local/repeat.json'):
        a,b,c,e,k,t,u,end=rec['pos'];x=rec['ids']
        require(not set(x[k:u])&set(x[a:b]+x[c:e]),'disjoint')
    for name in ['repeat','alone']:
        a=j[name+'Dose']
        require(np.max(abs(a[:,::2,2]/a[:,1::2,2]-1))<.025,'effective dose')
    z=np.load(D/'null/local/compatible.npz')
    for k in q['stable']:
        data=z[k['key']+'both']
        ids=[i for i in k['both']if not data[i,i]]
        require(not ids,'stable')
        for row in table('null','conditional'):
            if row['group']==k['key']and row['criterion']=='both'and row['subset']=='all':same(row['right'],len(k['both']),'stable')
    for row in table('three','retrieval'):
        a=np.load(D/'three/local/items.npz')[row['group']+row['part']+row['layer']]
        if row['scope']=='eval':continue
        same(row['exact'],(a[:,:,:,1].all((1,2))&(a[:,0,0,3]>=int(row['scope'][0]))).sum(),'rank')
    logs={}
    for job in ['native','bridge','heads']:
        lines=(D/job/'local/output.log').read_text('utf8').splitlines()
        require('saving 41/41'in lines[-1],'complete')
        logs[job]={k:max(float(l.split(k+'=')[1].split()[0])for l in lines)for k in ['peak_MiB','elapsed_s','shared_MiB']}
    result=dict(phase=4552,parent=PREV,success=success,code={x.name:sha(x)for x in sorted(HERE.glob('p4552_*.py'))},offline=True,archived=False,independentNode=False,tests=dict(checks),runtime=logs)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==result,'manifest')
    else:check_write(D,2**20);save(dest,result)
    print('checks',sum(checks.values()),dict(checks),logs,sha(dest))
if __name__=='__main__':audit()
