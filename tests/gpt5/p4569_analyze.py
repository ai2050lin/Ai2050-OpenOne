"""P4569 fixed-gallery and moving-gallery measurements, paired at the family level."""
from p4569_gpu import *
from functools import lru_cache
from collections import Counter
from itertools import product
out=U/'measure'
src=U/'clock2/local'
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-13)

def read_csv(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def write_table(fname,rows):
    with (out/fname).open('w',newline='',encoding='utf8')as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

a,inputs=b.inputs()
k=b.kernel()
fold=k['fold'];w=k['w'][0].astype(float)
genus=np.array([r['genus']for r in a])
family=np.array([r['family']for r in a])
gold=np.array([r['gold']for r in a])
valid=(genus[:,None]==genus[None,:])&(gold[:,None]==gold[None,:])
strict=k['strict']
pool=b.nowcase()[2]['pool']
need(pool.sum()==179 and strict.sum()==42 and not (strict&~pool).any(),'panel')
need(not w[:,fold[:,None]==fold[None,:]].any() and not (valid&(fold[:,None]!=fold[None,:])).any(),'folds')
tags=dict(strict=strict,pool=pool)
def center(x):
    return unit(x-np.stack([w[j]@x[:,j]for j in range(4)],1))

def lookup(query,target):
    scores=np.stack([query[:,j]@target[:,j^3].T for j in range(4)],1)
    return rank(scores)

def rank(scores):
    diag=np.arange(len(a))
    diff=np.where(valid[:,None,:],scores-scores[diag,:,diag][:,:,None],-np.inf)
    hit=(diff.max(-1)<1e-7)/(np.abs(diff)<1e-7).sum(-1)
    diff[diag,:,diag]=-np.inf
    gap=-diff.max(-1)
    gap[~k['ok']]=np.nan
    return hit,gap,diff.argmax(-1)

@lru_cache(None)
def weights(key):
    ids=np.array(key)
    g,gi=np.unique(genus[ids],return_inverse=True)
    fam,fi=np.unique(family[ids],return_inverse=True)
    eye=np.eye(len(fam))[fi].T/np.bincount(gi)[gi]
    draw=np.random.default_rng(4569).multinomial(len(fam),np.full(len(fam),1/len(fam)),4000)@eye
    return eye.sum(0)/len(g),draw/draw.sum(1,keepdims=True)

def est(mask,arr):
    ids=np.flatnonzero(mask)
    x=arr[ids].reshape(len(ids),-1).mean(1)
    need(np.isfinite(x).all(),'nan')
    avg,draw=weights(tuple(ids))
    return [float(avg@x),*np.quantile(draw@x,[.025,.975]).tolist()]

stats=[]
def report(group,metric,key,x,byform=False):
    for name,mask in tags.items():
        for title,part in ([('both',x),('taxon',x[:,:2]),('alternate',x[:,2:])] if byform else [('both',x)]):
            y,lo,hi=est(mask,part)
            stats.append(dict(panel=name,stage=group,metric=metric,arm=key,form=title,avg=y,lo=lo,hi=hi))

def score(x,ref=None):
    x=unit(x.astype(float).reshape(334,4,-1))
    if ref is None:
        u=center(x)
        return lookup(u,u)
    y=unit(ref.astype(float).reshape(334,4,-1))
    return lookup(unit(x-np.stack([w[j]@y[:,j]for j in range(4)],1)),center(y))

def base():
    prev=np.load(B/'retrieve/local/field.npz')
    prev0=np.load(OLD/'capture/local/embedding.npy')[:1336]
    hit,_,_=score(prev0)
    for key,z in [('B0',hit),('length',prev['B0_near_length'])]:
        if key=='B0':need(np.array_equal(z,prev['B0_near_other']),'embedding')
        report('base','hit',key,z)
    tok=[set(row['ids'][row['pos'][4]:row['pos'][5]+1])for row in inputs]
    def bigram(x):
        s=''.join(v for v in x.lower()if v.isalnum())
        return {s[i:i+2]for i in range(len(s)-1)}
    for key,vec in [('token',tok),('letters',[bigram(v['names'][j//2])for v in a for j in range(4)])]:
        scores=np.zeros((334,4,334))
        for i in range(334):
            for j in range(4):
                s=vec[i*4+j]
                for h in np.flatnonzero(valid[i]):
                    t=vec[h*4+(j^3)]
                    scores[i,j,h]=len(s&t)/max(1,len(s|t))
        report('base','hit',key,rank(scores)[0])
    return prev,prev0

def analyze():
    start=time.monotonic()
    check_write(U,128*2**20)
    meta=jsonread(src/'index.json')
    need(meta['state']=='completed','gpu')
    check(src.parent/'offline_plan.json',meta['plan'])
    for f,h in meta['files'].items():check(src/f,h)
    need(jsonread(src.parent/'offline_plan.json')['design']['arms']==ARMS,'order')
    out.mkdir()
    def log(n):
        s=time.monotonic()-start
        line=f'{clock()} analysis {n}/5 elapsed_s={s:.1f} ETA_s={s*(5-n)/n:.1f}'
        print(line,flush=True)
        with (out/'analysis.log').open('a')as f:print(line,file=f)
    prev,emb=base()
    arms=np.load(src/'arms.npy',mmap_mode='r')
    match={};gaps={};rivals={}
    f=arms[:,0]
    route=[]
    for l in range(8):
        steps=np.load(src/('steps%d.npy'%l))
        entry=[]
        for block,stage in enumerate(('attention','mlp')):
            line=[]
            for j,name in enumerate(('F','E','prefix')):
                hit,gap,_=score(steps[:,block,j])
                key=stage+str(l)+'_'+name
                report('development','hit',key,hit)
                report('development','gap',key,gap)
                line.append(est(strict,hit)[0])
                if l==7 and block==1:
                    if j<2:need(np.array_equal(hit,prev[name+'8_near_other']),'P4560 retrieval')
                    need(np.array_equal(steps[:,block,j],arms[:,j]),'pool')
            entry.append(line)
        route.append(entry)
        if l==3:log(1)
    log(2)
    for i,name in enumerate(ARMS):
        hit,gap,near=score(arms[:,i],f)
        match[name]=hit;gaps[name]=gap;rivals[name]=near
        for key,x in [('hit',hit),('gap',gap)]:report('fixed',key,name,x,True)
    log(3)
    for typ,q in [('hit',match),('gap',gaps)]:
        for op in ['cut','save']:
            x=np.stack([(q['F']-q[op+str(l)]) if op=='cut' else (q[op+str(l)]-q['E']) for l in range(8)])
            report('paired',typ,op+'0vsRest',x[0]-x[1:].mean(0),True)
            for l in range(8):report('paired',typ,op+str(l),x[l],True)
        for key,left,right in [('gate','gate','E'),('up','up','E'),('both','both','E'),('gateVsRoll','gate','rollGate'),
                ('upVsRoll','up','rollUp'),('FvsE','F','E'),('prefixVsE','prefix','E'),('gateVsUp','gate','up')]:
            report('paired',typ,key,q[left]-q[right],True)
    heads=P/'p4561/heads'
    idx=jsonread(heads/'local/index.json')
    check(heads/'local/pool8.npy',idx['files']['pool8.npy'])
    old=np.load(heads/'local/pool8.npy',mmap_mode='r')
    for l,i in [(0,1),(2,2)]:need(np.allclose(old[:,i],arms[:,8+l],rtol=1e-6,atol=1e-5),'P4561')
    hd={}
    for i,name in enumerate(jsonread(heads/'offline_plan.json')['design']['arms']):
        if i==0 or not name.endswith(('pair','ctrl')):continue
        hd[name]=score(old[:,i],f)[0]
        report('heads','hit',name,hd[name])
    for l in ['0','2','02']:
        for op in ['cut','save']:
            key=op+l
            report('heads','gain',key,(hd[key+'_pair']-hd[key+'_ctrl'])*(1 if op=='save'else -1),True)
    log(4)
    raw=np.load(src/'score.npy')[:,:,:11].astype(float)
    pred=raw.argmax(2)
    pred[(raw==raw.max(2,keepdims=True)).sum(2)>1]=-1
    ok=pred==np.repeat(gold,4)[:,None]
    behavior=[]
    z=raw-raw.mean(2,keepdims=True)
    for j,name in enumerate(ARMS):
        d=((z[:,j]-z[:,0])**2).sum(1)
        behavior.append(dict(arm=name,correct=int(ok[:,j].sum()),all4=int(ok[:,j].reshape(-1,4).all(1).sum()),
            lost=int((ok[:,0]&~ok[:,j]).sum()),gain=int((~ok[:,0]&ok[:,j]).sum()),changed=int((pred[:,j]!=pred[:,0]).sum()),meanD=float(d.mean())))
    write_table('behavior.csv',behavior)
    write_table('stats.csv',stats)
    owner=[]
    for i,s in enumerate(a):
        cur=dict(id=s['code'],strict=bool(strict[i]),pool=bool(pool[i]),count=int(valid[i].sum()),wrong=int(k['wrong'][i]) if k['ok'][i]else None,
           names=s['names'][:2],color=int(gold[i]),pred=pred[4*i:4*i+4].tolist())
        if k['ok'][i]:
            cur.update(hit=np.stack([match[key][i]for key in ARMS],1).round(6).tolist(),
                gap=np.stack([gaps[key][i]for key in ARMS],1).round(7).tolist(),rival=np.stack([rivals[key][i]for key in ARMS],1).tolist())
        owner.append(cur)
    panels={name:[est(mask,match[arm])[0]for arm in ARMS]for name,mask in tags.items()}
    doc=dict(schema='name_path.v1',snapshot=jsonread(src.parent/'offline_plan.json')['snapshot']['model_snapshot'],
        source=sha(src/'index.json'),arms=ARMS,owners=owner,panels=panels,trajectory=route,behavior=behavior,
        chance=est(strict,1/valid.sum(1))[0],colors=jsonread(LAST/'atlas/objects.json')['colors'])
    reuse=U/'reuse'
    for filename,h in jsonread(reuse/'index.json').items():check(reuse/filename,h)
    doc['cutSha']=jsonread(reuse/'checks.json')
    doc['reuse']=read_csv(reuse/'reuse.csv')
    for filename,h in jsonread(U/'span/index.json').items():check(U/'span'/filename,h)
    doc['span']=read_csv(U/'span/stats.csv')
    hashes=[hashlib.sha256(row)for row in emb]
    for l in range(8):
        for h,row in zip(hashes,np.load(src/('steps%d.npy'%l))):h.update(row)
    doc['spanSha']=[h.hexdigest() for h in hashes]
    save(out/'identity.json',doc)
    log(5)
    save(out/'index.json',dict(script=sha(Path(__file__)),source=doc['source'],files={f.name:sha(f) for f in out.iterdir()}))
    print(sha(out/'identity.json'))

if __name__=='__main__':analyze()
