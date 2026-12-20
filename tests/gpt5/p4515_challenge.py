"""Unchanged set of 616, full 2x2 position and answer-prefix analysis."""
from p4515_order import *
V15=R15/'challenge'
VPLAN=dict(goal='For every one of the 109 eligible mixed genera compare four NP/PN x long/short layouts on the P4478 wording, and all ten predeclared full-vocabulary outcomes. The original P4477 card counts toward eligibility only. No development after responses. Quantify transfer of the centered 11-score deviation via hs33..39 as in residual. Give each genus equal weight, held-family single nonnegative gain with refitted bootstrap on 56 families.',
  grid='Form axis bits: 0 NP long, 1 NP short, 2 PN long, 3 PN short. For each change pair source with target by XOR on these axes; cross name or keep same. Hold all 109 fixed for every comparison. Same input diagnostic only. Compare two orders, two prefixes, both or just name; no inference about the source of semantic features. All outcomes previously exposed except genuinely new phrasings. Individual candidate status needs both labels on a same-genus pair each correct across all ten. Also report strict which cannot gain previously failed candidates.',code=file_sha(HERE/'p4515_order.py'))
def refit15(x,y,f):
    # Derive other-family numerator and denominator separately in each family draw
    a=(x*x).reshape(len(x),-1).mean(1);b0=(x*y).reshape(len(x),-1).mean(1);c=(y*y).reshape(len(x),-1).mean(1)
    names,id=np.unique(f,return_inverse=True);w=draw14(names)
    vals=np.stack([np.bincount(id,weights=z)for z in [a,b0,c]],1)
    tot=w@vals;slope=np.maximum(0,(tot[:,1,None]-w*vals[:,1])/np.maximum(tot[:,0,None]-w*vals[:,0],1e-12))
    v=(w*(2*slope*vals[:,1]-slope*slope*vals[:,0])).sum(1)/tot[:,2]
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
def challenge15(q,log):
    items,qs,orig,full,y=panels15(q);r=read(OD/'questions.json');idx=np.array([v['i'] for v in r[::6]])
    n=len(idx);a=retrieve15(r).reshape(n,3,2,16)
    all0=np.concatenate([orig[idx,1:2],a],1);chosen=winner15(all0,q)
    answer=np.concatenate([full[idx,:1],chosen],1)
    yes=answer==y[idx,None,None]
    stable=yes.all((1,2));old=yes[:,:2].all((1,2))
    table=[];rows=[]
    for j,i in enumerate(idx):
        u=items[i];words=[inv.HUES[k] if k>=0 else '?' for k in answer[j].ravel()]
        table.append(dict(case=u['code'],family=u['family'],genus=u['genus'],taxon=u['taxon'],common=u['common'],strict=u['strict'],
            reference=inv.HUES[y[i]],answers=' '.join(words),prior=bool(old[j]),stable=bool(stable[j]),hits=int(yes[j].sum())))
    def eligible(mask):
        groups=defaultdict(set)
        for j in np.flatnonzero(mask):groups[items[idx[j]]['genus']].add(y[idx[j]])
        return dict(n=int(mask.sum()),both=sorted(k for k,v in groups.items() if len(v)>1))
    strict=np.array([items[i]['strict']for i in idx])
    stats=dict(prior=eligible(old),extended=eligible(stable),strict=eligible(strict&stable),strictPrior=eligible(strict&old),
        counts=yes.sum(0).tolist(),modal=behavior15(a,q),pilot=behavior15(np.load(OD/'pilot.npy'),q))
    need(stats['prior']['both']==book(INF)['hits'],'prior set')
    lens,_=native_weights(q);latent=[]
    layers=list(range(33,40))
    for d in [RD,DG,OD]:files15(d,[f'hs{l}.npy' for l in layers])
    for l in layers:
        raw=load15(qs,l).reshape(-1,2,2,4,5120)[idx,1,:,3]
        fresh=retrieve15(r,l)[:,3].reshape(n,3,2,5120)
        h=np.concatenate([raw[:,None],fresh],axis=1)
        latent.append(lens(f64(h).astype('f')).astype(float))
        log('hs'+str(l),l-32,8)
    latent=np.mean(latent,0)
    sets=genus15([items[i] for i in idx],y[idx],np.ones(n,bool))
    need(len(sets)==109,'genera')
    f=np.array([k[0]for k,i in sets]);features=[];target=[]
    for _,i in sets:
        for d,out in [(latent,features),(all0[...,:11].astype(float),target)]:
            z=d[i];out.append(centered15(z-z.mean(0))/np.sqrt(len(i)))
    scores={}
    for shift in range(4):
        for switch in [0,1]:
            tag=['none','suffix','order','both'][shift]+('_other' if switch else '_same')
            x=[v[:,np.arange(4)^shift][:,:,np.arange(2)^switch]for v in features]
            # Flatten for genus-weighted fit without padding.
            reduced=[]
            for v,t in zip(x,target):
                ux=np.linalg.norm(v);dot=(v*t).sum();normT=np.linalg.norm(t)
                proj=dot/max(ux,1.e-12);reduced.append([ux,proj,np.sqrt(max(0,normT**2-proj**2))])
            xx,b0,c=np.array(reduced).T;source=np.column_stack([xx,np.zeros_like(xx)])
            s=refit15(source,np.column_stack([b0,c]),f)
            eq(s[0],score0(np.column_stack([b0,c]),cross15(source,np.column_stack([b0,c]),f)))
            scores[tag]=s;rows.append(dict(test=tag,R=s[0],low=s[1],high=s[2]))
    log('finish',8,8)
    return dict(stats=stats,R=scores),table,rows
if __name__=='__main__':stage15(V15,challenge15,VPLAN,[A15,G15,F15,RES,INF,ORDER15])
