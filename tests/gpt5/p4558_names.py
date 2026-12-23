"""Re-evaluate disambiguation against genuine third names in P4553 and two fresh questions."""
from p4558_third import *
def paired(G,L,i,j,reg):
    scores=[]
    for f in [0,1]:
        x=4+f;y=2*reg+1-f
        z=G[L[i,i],x,y]+G[L[j,j],x,y]-G[L[i,j],x,y]-G[L[j,i],x,y]
        r=(2-2*G[L[i,j],x,x])*(2-2*G[L[i,j],y,y])
        scores.append(z/r.clip(min=1.e-18)**.5)
    return np.stack(scores,1)
def run(d,store):
    bank,prior=old53();n=len(bank);v=field('third');mat=doc()
    known={s['family']for s in mat['subjects']};new=np.array([r['family']not in known for r in bank])
    gold=np.array([r['gold']for r in bank]);before=(classify(prior[...,:11])==gold[:,None,None]).all((1,2))
    top=classify(v['score'][...,:11]);ok=top==gold[:,None,None,None];full=ok.all((1,2))
    L=np.full((n,n),-1,int);L[tuple(v['edges'])]=np.arange(v['edges'].shape[1])
    a,b=np.where(np.triu(L>=0,1));require(len(a)==1056,'roster')
    changed=np.array([not v['retained']for v in bank]);chg=changed[a]&changed[b]
    plain=np.array([not any(set(bank[i]['tokens'][2])&set(bank[j]['tokens'][r])or tri(bank[i]['names'][2])&tri(bank[j]['names'][r])
                   for i in (u,w)for j in (u,w)for r in range(2))for u,w in zip(a,b)])
    same=gold[a]==gold[b];family=new[a];require(np.array_equal(family,new[b]),'genus family')
    masks=dict(all=np.ones(len(a),bool),changed=chg,changedSame=chg&same,changedDiff=chg&~same,
        strict=chg&plain,strictSame=chg&plain&same,newFamily=family,changedNew=chg&family)
    table0=[];cases=[];results=[];measures={};behavior=[]
    for label,mask in [('all',np.ones(n,bool)),('newFamily',new),('changed',changed),('priorPerfect',before),('other',~before)]:
        for j,h in enumerate(ARMS):
            ids=np.flatnonzero(mask)
            b0=ok[mask,...,0];b1=ok[mask,...,j]
            answers=dict(sample=label,arm=h,n=len(ids),nPrompt=b1.size,correct=int(b1.sum()),
                lost=int((b0&~b1).sum()),gain=int((~b0&b1).sum()),six=int(full[ids,j].sum()),
                bothOld=int(before[ids].sum()),all12=int((full[ids,j]&before[ids]).sum()),
                samePair=int((mask[a]&mask[b]&full[a,j]&full[b,j]&same).sum()),
                diffPair=int((mask[a]&mask[b]&full[a,j]&full[b,j]&~same).sum()))
            behavior.append(answers)
    for i,r in enumerate(bank):
        cases.append(dict(code=r['code'],family=r['family'],genus=r['genus'],gold=gold[i],newFamily=bool(new[i]),
            changed=bool(changed[i]),old6=bool(before[i]),new6=bool(full[i,0]),current=r['names'][0],history=r['names'][1],
            common=r['names'][2],top=top[i,...,0].tolist(),early=top[i,...,1].tolist(),mid=top[i,...,2].tolist()))
    for depth in [0,8,12,16,20]:
        field0=v['gram'+str(depth)].astype(float)
        sims=np.stack([[paired(m,L,a,b,k)for k in range(2)]for m in field0])
        measures['h'+str(depth)]=sims
        T=score49(sims).mean(-1)
        if depth==0:base=T[0]
        for label,mask in masks.items():
            idx=np.flatnonzero(mask)
            if not len(idx):continue
            rows=[bank[i]for i in a[idx]];g=meta49(rows);agg=group49(rows)if g['families']>=4 else None
            for k,reg in enumerate(['current','history']):
                hit=T[:,k][:,idx]
                for j,h in enumerate(ARMS[:len(hit)]):
                    r=dict(**g,sample=label,form=reg,level=depth,arm=h)
                    results.append(add(r,agg,dict(hit=hit[j],cos=sims[j,k,idx].mean(-1),vsF=hit[j]-hit[0],vsEmb=hit[j]-base[k,idx]),{}))
                if len(hit)==4:
                    table0.append(add(dict(**g,sample=label,level=depth,form=reg),agg,
                        dict(earlyLoss=hit[0]-hit[1],midLoss=hit[0]-hit[2],prefixLoss=hit[0]-hit[3],
                            midControl=hit[3]-hit[2],earlyMid=hit[2]-hit[1],adv=hit[0]-base[k,idx]),{}))
    for key,rows in [('behavior',behavior),('comparison',table0),('cases',cases),('results',results)]:check41(d,key+'.csv',rows,store)
    pack(d,'scores.npz',dict(a=a,b=b,top=top,all6=full,prior=before,**measures,**masks),store)
if __name__=='__main__':
    spec=dict(SPEC,metrics="P4553 roster. Primary cross-prefix common-to-accepted and common-to-historical with both epithets changed. Equal genus where >=4 families, family bootstrap intervals. Cases of same gold and all cross-spelling pairs token and trigram disjoint. Evaluate all-six per plant, all-twelve per pair, all 12 per plant across old and new frames separately. No use of old success to choose intervention.")
    calc(protocol('names',spec,['names','third','materials'],['third','materials']),run)
