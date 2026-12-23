"""Measured counterfactuals. All comparisons paired; color, response preservation and routing are separate."""
from p4551_base import *
from p4551_native import ARMS
ALL=ARMS+['phrase']
def sets(items,small=True):
    n=len(items);group0=np.array([v['group']for v in items])
    core=np.arange(n)<80;eq=np.array([v['matched']for v in items])
    same=np.array([v['gold'][0]==v['gold'][1]for v in items])
    masks=dict(core=core,same=core&same,different=core&~same,plain=core&np.array([v['plain']for v in items]),
        equal=(core|(group0=='aligned'))&eq,eqSame=(core|(group0=='aligned'))&eq&same)
    if small:masks.update(assay=group0=='assay',extra=group0=='extra')
    for k,m in masks.items():
        rows=[items[i]for i in np.flatnonzero(m)]
        # Enriched and demonstration panels only receive raw, unweighted point estimates.
        agg=group49(rows)if k not in ['assay','extra']else None
        named=meta49(rows)
        if k=='assay':named.update(families='',genera='')
        yield dict(group=k,**named),m,agg
def add(row,agg,means,pairs):
    if agg is not None:
        summary49(row,agg,means)
        if pairs:ratios(row,agg,**pairs)
    else:
        for k,v in means.items():row.update({k:float(v.mean()),k+'Lo':'',k+'Hi':''})
        for k,(a,b)in pairs.items():row.update({k:float(a.sum()/b.sum())if b.sum()>0 else '',k+'Lo':'',k+'Hi':''})
    return row
def parts(data,n):
    v=data['score'].astype(float).reshape(n,2,2,2,len(ALL),15)
    fp=data['fp'].astype(float).reshape(n,2,2,2,len(ALL),11)
    q=data['qk'].astype(float).reshape(n,2,2,2,len(ARMS),2,8,2)
    L=q[...,0].mean(-1)
    return v,fp,L,q[...,1].mean(-1)
def deltas(y):
    c=center(y)
    return (c[:,:,:,0]-c[:,:,:,1]).mean(2)
def pair_metrics(error,k):
    keys=error.shape[1]
    other={'S':'W','W':'S','X':'Y','Y':'X','K':'V','V':'K','early':'middle','late':'middle','middle':'late'}
    j=ARMS.index(other.get(ARMS[k],'C'));require(j<keys,'arms')
    e=error[:,k];d=error[:,1]
    return dict(gain=(d-e,d),gap=(error[:,j]-e,d))
def run(d,store):
    p=read(D/'native/offline_plan.json');items=roster()['items'];n=len(items)
    require(p['design']['arms']==ARMS and n==151,'fields')
    z=np.load(D/'native/local/field.npz');s,fp,L,M=parts(z,n)
    gold=np.array([v['gold']for v in items])
    base=np.load(SRC50/'native/local/field.npz')
    checks={}
    for key,old in [(0,0),(1,8)]:
        require(read(SRC50/'native/offline_plan.json')['design']['arms']['name'][old] in ['F','inCue0'],'old arm')
        for col,prev0 in [('last','nameH'),('score','nameS')]:
            drift=int(np.count_nonzero(z[col][:824,key]!=base[prev0][:,old]))
            checks[col+str(key)]=drift;require(drift==0,'P4550 '+col)
    # Precision check for frozen QK logits aggregated in P4550 by double logsumexp.
    raw0=np.load(SRC50/'attention/local/byPair.npz')['full']
    dif=np.max(abs(raw0[:,:,[0,2]]-signed(L)[:103,:,:2]))
    checks['maxD']=float(dif);require(dif<2e-5,'QK drift')
    first=classify(s[...,:11]);truth=gold[:,None,None,:,None]
    full=np.full(first.shape,-1)
    for j,c in enumerate(p['choices']):full[np.isin(s[...,11],c)&(s[...,13]>s[...,14])]=j
    rows=[];counts=[];attention=[];small=[]
    metrics={'native':s[...,:11],'fpRead':fp}
    raw={'gold':gold,'D':signed(L),'top':first,'vocab':full}
    for mode,Y in metrics.items():
        y=center(Y)
        v=deltas(Y);raw[mode]=v
        label=classify(Y);ok=label==truth
        for tag,mask,agg in sets(items):
            for r in [0,1]:
                q=v[mask,r];b=q[:,0];g=gold[mask];ix=np.arange(len(b))
                loss=sq(q-b[:,None])
                e=sq(b)
                a=ok[mask,r];u=y[mask,r];err=sq(u-u[:,:,:,:1]).mean((1,2))
                margin=(q[ix,:,g[:,0]]-q[ix,:,g[:,1]])*.5
                for k,key in enumerate(ALL):
                    entry=dict(**tag,mode=mode,reg=r,arm=key)
                    hit=a[...,k];same=a[...,0];cut=a[...,1]
                    summary=dict(rate=hit.mean((1,2)),margin=margin[:,k],delta=margin[:,k]-margin[:,1],energy=e,
                        damage=loss[:,k],wins=score49(loss[:,1]-loss[:,k]),accuracyChange=hit.mean((1,2))-cut.mean((1,2)))
                    if key!='phrase':
                        ratios0=pair_metrics(loss,k)
                        ratios0.update(promptGain=(err[:,1]-err[:,k],err[:,1]),R=(e-loss[:,k],e))
                        rows.append(add(dict(entry),agg,summary,ratios0))
                    counts.append(dict(**entry,correct=int(hit.sum()),all4=int(hit.all((1,2)).sum()),all8=int(ok[mask,:,:,:,k].all((1,2,3)).sum()),lost=int((same&~hit).sum()),
                        rescued=int((same&~cut&hit).sum()),broken=int((same&cut&~hit).sum()),flip=int((label[mask,r,:,:,k]!=label[mask,r,:,:,0]).sum()),
                        ceiling=int((same&~cut).sum()),fullVocab=int((full[mask,r,:,:,k]==g[:,None,:]).sum())if mode=='native'else ''))
    for tag,mask,agg in sets(items):
        for r in range(2):
            for h,name in enumerate(['early','ctrl']):
                v=L[mask,r,:,:,:,h];c=signed(L)[mask,r,:,h]
                t=score49(v*np.array([[1,-1],[-1,1]])[None,:,:,None]).mean((1,2))
                err=(c-c[:,:1])**2
                for k,key in enumerate(ARMS):
                    row=dict(**tag,model=name,reg=r,arm=key)
                    vals=dict(D=c[:,k],rate=score49(c[:,k]),slot=t[:,k],shift=score49(c[:,k])-score49(c[:,1]),mass=M[mask,r,:,:,k,h].mean((1,2)))
                    attention.append(add(row,agg,vals,pair_metrics(err,k)))
    old=np.load(SRC50/'native/local/field.npz')['ordinalS'][:,0,:11].reshape(103,2,2,2,11)
    for i,v in enumerate(items):
        for r in range(2):
            for j,key in enumerate(ALL):
                a=first[i,r,:,:,j]
                small.append(dict(i=i,group=v['group'],reg=r,arm=key,top=a.tolist(),gold=gold[i].tolist(),correct=int((a==gold[i]).sum()),
                    oldOrdinal=classify(old[i,r]).tolist()if i<103 and key=='phrase'else '',order=[v['names'][b][1-r]for b in [0,1]],
                    D=float(raw['D'][i,r,j,0])if j<len(ARMS)else '',sse=float(sq(raw['native'][i,r,j]-raw['native'][i,r,0]))))
    for name,table in [('color',rows),('counts',counts),('attention',attention),('pairs',small)]:
        check41(d,name+'.csv',table,store)
    pack(d,'effects.npz',raw,store)
    if store:save(d/'control.json',checks)
    else:require(read(d/'control.json')==checks,'control')
    print('replay',checks)
if __name__=='__main__':
    spec=dict(SPEC,analysis='P4550 F,C=0,8 native bfloat16 final and score exact. D drift <2e-5. Primary error Δ centered logits per pair after averaging two list orders; gain from cut, gap against paired control W,S,Y,X,V,K for S,W,X,Y,K,V and middle for early and late; middle vs late, others vs cut. Same formula for D. Counts all unique maximum, raw hit counts and loss. phrase only behavior.')
    calc(protocol('measure',spec,['native','measure'],['native','roster']),run)
