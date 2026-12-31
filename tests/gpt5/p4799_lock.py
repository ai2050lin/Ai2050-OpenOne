from p4799_panel import *
def analyze(doc,rows):
    # Between-name fluctuations within (template, part). No intervention endpoints used.
    b=rows[:172];f=np.load(R/'base/trace.npz')
    def dummies(key):
        a=np.array([x[key]for x in b]);return (a[:,None]==np.unique(a)[None,:]).astype(float)
    F,S,C=[dummies(k)for k in ('form','slot','label')]
    def residual(X,Y):
        return Y-X@np.linalg.lstsq(X,Y,rcond=None)[0]
    strata=(F[:,:,None]*S[:,None,:]).reshape(len(b),-1)
    heads={}
    for j in range(26,36):
        Y=f['head'+str(j)][:,:,1:].astype(float)
        v=residual(strata,Y.reshape(len(b),-1)).reshape(Y.shape)
        power=(v**2).mean(0)
        score=power.sum(1);idx=np.argsort(-score)
        heads[str(j)]=dict(sel=int(idx[0]),ctrl=int(idx[1]),score=score.tolist(),gate=power[:,:16].sum(1).tolist(),up=power[:,16:].sum(1).tolist(),share=f['head'+str(j)][:,:,0].mean(0).tolist())
    z=np.load(R/'base/raw36_0.npz')['z'][:172,:16].astype(float)
    p=(z*z).sum(0)+1e-12
    def rss(*xs):return (residual(np.hstack(xs),z)**2).sum(0)
    err=rss(F,S,C)
    hue=(rss(F,S)-err)/p;slot=(rss(F,C)-err)/p;common=len(z)*z.mean(0)**2/p
    avail=set(range(16));groups={}
    for name,v in [('hue',hue),('slot',slot),('shared',common),('rest',err/p)]:
        sel=sorted(avail,key=lambda k:-v[k])[:4];groups[name]=sel;avail-=set(sel)
    return heads,dict(hue=hue.tolist(),slot=slot.tolist(),shared=common.tolist(),other=(err/p).tolist(),sets=groups)
def choose(doc,b):
    read_old=read(parent/'base/outputs.json')
    old={a['family']for a in b[:172]};valids=[i for i,x in enumerate(b)if eligible(x)]
    validset=set(valids)
    pairs=[i for i in range(0,len(b),2) if i in validset and i+1 in validset and len(doc['seq'][i])==len(doc['seq'][i+1]) and doc['spans'][i]==doc['spans'][i+1] and doc['seq'][i][:doc['spans'][i][-1]+1]==doc['seq'][i+1][:doc['spans'][i][-1]+1]]
    def donor(i,part,same):
        x=b[i];L=len(doc['seq'][i]);opp=b[i^1]
        options=[k for k in valids if b[k]['family']!=x['family']and b[k]['entity']!=x['entity']and b[k]['name']!=x['name'] and (x['slot']==b[k]['slot'])==part and (b[k]['label']==x['label'])==same and b[k]['form']==x['form']]
        if not options:return None
        def priority(k):
            identical=len(doc['seq'][k])==L and len(doc['spans'][k])==len(doc['spans'][i])
            return (not identical,not same and b[k]['label']!=opp['label'],same and x['tokens'][0]!=b[k]['tokens'][0],(k^1)not in validset,abs(len(doc['seq'][k])-L),k)
        return min(options,key=priority)
    details={}
    for i in pairs:
        for j in (i,i+1):
            z={k:donor(j,s,v)for k,s,v in [('ss',True,True),('sd',True,False),('ds',False,True),('dd',False,False)]}
            def exact(k):return k is not None and len(doc['seq'][j])==len(doc['seq'][k])and len(doc['spans'][j])==len(doc['spans'][k])
            z.update(complete=all(z[k] is not None for k in ('ss','sd','ds','dd')),matched=exact(z['ss'])and exact(z['sd']),unseen=b[j]['family']not in old)
            details[j]=z
    def key(i):
        t=[details[i],details[i+1]]
        return (-sum(a['matched']for a in t),-sum(a['complete']for a in t),-sum(a[k]!=None for k in ('ss','sd','ds','dd')for a in t),i)
    picked=[]
    for same,cap in [(False,70),(True,20)]:
        pool=sorted([i for i in pairs if i>=172 and (b[i]['label']==b[i+1]['label'])==same],key=key)
        used=set();taken=[]
        for field in ('family','entity'):
            for i in pool:
                if i in taken or len(taken)>=cap or any(b[u][field]==b[i][field]for u in taken):continue
                taken.append(i)
        picked+=taken
    # Replay all previous group injuries as an explicit development stratum, no holdout claim.
    oldloss=[r['seq'] for r in read(parent/'fixed/outputs.json') if r['arm']=='deep36' and not valid(dict(r,at=0,colors=parse(r['text'],r['stop'])[0],state=parse(r['text'],r['stop'])[2],label=read_old[r['seq']]['label']))]
    legacy=read(parent/'test.json')['pairs']
    fallback=[i for i in pairs if i<172 and any(n in oldloss for n in (legacy[i//2],legacy[i//2]+1))]
    picked+=fallback
    cases=[j for i in picked for j in [i,i+1]]
    return pairs,picked,[details[i]for i in cases]
def build():
    verify(R/'seal.json');p=read(R/'panel.json');b=checked('base')
    heads,parts=analyze(p,b);pairs,sel,info=choose(p,b)
    print('eligible, selected, old, unseen, matched, all4',len(pairs),len(sel),sum(i<172 for i in sel),sum(v['unseen']for v in info)//2,sum(v['matched']for v in info),sum(v['complete']for v in info))
    print('heads',[(j,x['sel'],x['ctrl'])for j,x in heads.items()]);print('sets',parts['sets'])
    print('sample',[(i,b[i]['name'],b[i]['label'],b[i+1]['label'],b[i]['form'])for i in sel[:24]])
    if 'lock'in sys.argv:
        assert not (R/'lock.json').exists()
        write(R/'test.json',dict(**p,pairs=sel,eligible=pairs,heads=heads,groups36=parts,info=info))
        write(R/'lock.json',links([R/'test.json',R/'base/done.json',R/'cross.md',R/'seal.json',src/'p4799_lock.py',src/'p4799_route.py']))
if __name__=='__main__':build()
