"""Frozen P4747 contrasts, with separate diagnostics for forced candidates and vocabulary."""
from p4747_panel import *
from tools.power_analysis import check_phase
def mse(x):
    a=x.astype(float)-x[0].astype(float)
    return 2*(center(a)**2).sum(-1)/(a.shape[-1]-1)
def summarize(values):
    a=values.reshape(-1,8,values.shape[-1]).mean(1)
    rng=np.random.default_rng(4747)
    boot=np.concatenate([a[rng.integers(0,len(a),(200,len(a)))].mean(1)for _ in range(50)])
    return np.stack([a.mean(0),*np.quantile(boot,[.025/12,1-.025/12],axis=0),(a>0).sum(0)],1)
def fate(ok,loss,mask):
    risk=ok[0]&~ok[loss]&mask
    safe=ok[0]&ok[loss]&mask
    return dict(n=int(mask.sum()),original=int((ok[0]&mask).sum()),lost=int(risk.sum()),rescued=ok[:,risk].sum(1).tolist(),
                added=(~ok[:,safe]).sum(1).tolist(),total=ok[:,mask].sum(1).tolist())
def chain(tag):
    d=R/tag;doc=read(prev/f'{tag}.json');rows=doc['rows'][:N];s=np.load(d/'chain.npz')
    assert np.isfinite(s['logits']).all()and np.isfinite(s['kl']).all()
    lab=np.array([r['gold']for r in rows]);y=s['logits'][:,:,:11].astype(float);e=mse(y)
    full=s['tokens'][:,:,0]==np.array(doc['cols'])[lab,0];ok=y.argmax(-1)==lab
    assert len(e)==24
    terms={'Z-X':e[4]-e[3],'mean-X':e[1]-e[3],'T-L':e[5]-e[6],'Z-L':e[4]-e[6],
        'ZZ-XZ':e[20]-e[19],'ZZ-LZ':e[20]-e[22],'freeZ-XZ':e[16]-e[19]}
    matched=e[8:16].reshape(4,2,N).mean(1);goal,rand,near,control=matched
    terms.update(raw=goal-near,adjusted=goal-near-rand+control)
    v=np.stack(list(terms.values()),1)
    stats=summarize(v);passed=[bool((part[:,1]>0).all())for part in np.split(stats,[2,4,7])]
    extra=dict(trueZ=e[16]-e[18],matchedZ=e[17]-e[19],TvsL_Z=e[21]-e[22],
               shuffle=e[7]-e[3],shuffleZ=e[23]-e[19],interaction=(e[20]-e[19])-(e[4]-e[3]),
               goalBio=goal-rand,neighborBio=near-control,goalNeg=e[8]-e[12],goalPos=e[9]-e[13])
    adjunct=summarize(np.stack(list(extra.values()),1))
    old=np.load(prev/tag/'metrics.npz')
    masks=dict(main=np.ones(N,bool),**{k:old['mask_'+k][:N] for k in ('daily','plant','known','clean','q0','q1')})
    l=np.load(d/'energy.npz');w=l['changes'].astype('float32');t=l['delta']
    p=np.load(d/'pred.npy',mmap_mode='r')
    raw=w[0::2]-w[1::2];shift=t[0::2]-t[1::2]
    def norm2(x):return np.einsum('ijk,ijk->j',x,x,dtype=float)
    def sim(x,y):return np.einsum('ijk,ijk->j',x,y,dtype=float)/np.sqrt(norm2(x)*norm2(y)).clip(1e-14)
    effects=np.stack([sim(p[i],t[::2])for i in range(4)]+[sim(p[0]-p[1],shift),sim(p[3]-p[1],shift),sim(p[2]-p[1],shift)],1)
    den=norm2(raw);individual=norm2(shift);predict=norm2(shift-(p[0]-p[1]))
    def table(q):
        return dict(n=int(q.sum()),E=e[:,q].mean(1).tolist(),kl=s['kl'][:,q].astype(float).mean(1).tolist(),
              matched=matched[:,q].mean(1).tolist(),terms=v[q].mean(0).tolist(),cos=effects[q].mean(0).tolist(),
              individual=individual[q].sum()/den[q].sum(),predicted=1-predict[q].sum()/individual[q].sum(),
              delete=fate(ok,1,q),blocked=fate(ok,16,q),fullDelete=fate(full,1,q),fullBlocked=fate(full,16,q))
    result=dict(arms=read(d/'arms.json')['chain'],passed=passed,tests=dict(zip(terms,stats.tolist())),
        diagnostic=dict(zip(extra,adjunct.tolist())),subsets={k:table(m) for k,m in masks.items()},power=check_phase(.2,384,1,.05/12))
    write(R/f'{tag}_chain.json',result)
    np.savez(d/'computed.npz',effect=effects,errors=e,terms=v,winners=y.argmax(-1),lab=lab,mask=masks['clean'])
    print(tag,passed,np.round(stats[:,:3],5),flush=True)

def identity(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows'];items=read(R/'panel.json')
    n=len(items);m=n*2;match=np.load(d/'match.npz');a=np.load(d/'natural.npz');b=np.load(d/'identity.npz')
    cols=np.array(doc['cols'])[:,0];lab=np.array([r['gold'] for r in rows])
    vals=a['logits'][0].reshape(2,2,m,15);y=np.stack([vals[:,0,:,:11].argmax(2),vals[:,1,:,11:].argmax(2)+11],1).ravel()
    ok=(y==lab).reshape(2,2,n,2);voc=(a['tokens'][0,:,0]==cols[lab]).reshape(2,2,n,2)
    qual=ok.all((1,3));ff=voc.all((1,3))
    assert np.array_equal(qual[0],match['ok'])
    assert np.max(abs(vals[0].reshape(-1,15)-match['cal']))<.001
    pairs=match['pairs'];w,r,h=pairs.T
    for i,v in enumerate(items):
        for q,pair in enumerate(pairs[i]):
            if pair>=0:
                assert i!=pair and items[pair]['color']==v['color']and (items[pair]['season']==v['season'])==(q==0)
    valid=(w>=0)&(r>=0)
    both=qual.all(0);free=ff.all(0)
    def all3(z):return valid&z&z[w]&z[r]
    sale=valid&both&both[w];strict=all3(both)
    sf=np.array([a['family']==items[j]['family']for a,j in zip(items,w)])
    tokens=[{z['ids'][i]for i in z['N']}for z in rows[-m:]]
    clean=np.array([not(tokens[i]&tokens[i+1])for i in range(0,m,2)])
    groups=dict(eligible=valid,calibrated=all3(qual[0]),testOnly=all3(qual[1]),receiver=valid&both,same=sale,
        strict=strict,noOverlap=strict&clean,withinFamily=strict&sf,strictFull=all3(free),bothOther=strict&(h>=0)&both[h])
    truth=lab[-m:];S=b['logits'][:,:,11:].astype(float);pred=S.argmax(-1)+11
    cand=pred==truth;full=b['tokens'][:,:,0]==cols[truth];E=mse(S)
    assert np.max(abs(vals[1,1,:,11:]-S[0]))<.001
    assert np.max(abs(S[0]-S[2]))<.001
    def details(z):
        z=z.repeat(2)
        f=fate(cand,1,z);g=fate(full,1,z)
        for hit,summary in ((cand,f),(full,g)):
            lost=z&hit[0]&~hit[1]
            summary.update(onlyTrue=int((lost&hit[3]&~hit[4]).sum()),onlySame=int((lost&~hit[3]&hit[4]).sum()))
        return dict(cand=f,full=g,donors=len(set(w[z[::2]].tolist())),stressors=len(set(r[z[::2]].tolist())),
            e=E[:,z].mean(1).tolist()if z.any()else None)
    counts={k:int(z.sum()) for k,z in groups.items()}
    info=dict(n=n,counts=counts,arms=read(d/'arms.json')['identity'],countBoth=both.sum().item(),countFree=int(free.sum()),
         countsByPrompt=ok.sum((2,3)).tolist(),freeByPrompt=voc.sum((2,3)).tolist(),
         sums=qual.sum(1).tolist(),seasons=Counter(str(r['season'])for r,v in zip(items,both)if v),
         groups={k:details(z)for k,z in groups.items()})
    # 'other' is meaningful only for h>=0. When a donor is absent, raw rows are kept, never treated as evidence.
    write(R/f'{tag}_identity.json',info)
    np.savez(d/'qualified.npz',both=both,winner=pred,goal=truth,natural=y,vocabHit=voc,cal=qual,**groups)
    print(tag,'eligible',counts,'strict',info['groups']['strict']['cand'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:
        chain(tag)
        identity(tag)
