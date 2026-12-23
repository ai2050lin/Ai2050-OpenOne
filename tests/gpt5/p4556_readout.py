"""Full scores, natural answers, contrast damage, and oracle restoration."""
from p4556_identification import *
def compare(scores,labels,doc,reference=0,cut=1):
    rows=[];hits=[];extra=[]
    sub,pairs=doc['subjects'],doc['pairs'];ij=np.array([v['ids']for v in pairs])
    truth=np.array([r['gold']for r in sub])
    top=classify(scores);ok=top==truth[:,None,None,None]
    same=ok[ij].all((1,2,3));u=center(scores)
    y=u[ij[:,0]]-u[ij[:,1]]  # pair,context,form,arm,hue
    delta=y.mean(1);interaction=y[:,1]-y[:,0]
    def cost(x):return sq(x-x[:,:,reference:reference+1])
    E=cost(delta);J=cost(interaction)
    for g,ids,agg in sets(pairs):
        perfect=same[ids,reference]
        good=int(perfect.sum());families=len(set(pairs[j]['family']for j in ids[perfect]))
        for r in ['both','common','science']:
            sl=slice(None)if r=='both'else slice(0,1)if r=='common'else slice(1,2)
            def avg(t):return t[ids,sl].mean(1)
            T=avg(sq(delta[:,:,reference]));S=avg(sq(interaction[:,:,reference]))
            C=avg(E[:,:,cut]);baseJ=avg(J[:,:,cut])
            for j,tag in enumerate(labels):
                e=avg(E[:,:,j]);rem=avg(J[:,:,j])
                ac=avg(dot(delta[:,:,j],delta[:,:,reference]))
                b=avg(sq(delta[:,:,j]))
                D=avg(dot(interaction[:,:,reference]-interaction[:,:,j],interaction[:,:,reference]))
                rows.append(add(dict(**g,form=r,arm=tag,perfect=good,famCorrect=families,now=int(same[ids,j].sum())),agg,
                    dict(closer=score49(C-e)),dict(damage=(e,T),slope=(ac,T),residualEnergy=(b,T),G=(C-e,C),
                    contextLoss=(D,S),contextDamage=(rem,S),restoreContext=(baseJ-rem,baseJ))))
    for g,ids,agg in sets(sub):
        t=ok[ids];natural=t[...,reference];broken=natural&~t[...,cut]
        for j,tag in enumerate(labels):
            a=t[...,j];lost=natural&~a
            hits.append(add(dict(**g,arm=tag,count=int(a.size),correct=int(a.sum()),perfect=int(a.all((1,2)).sum()),
                damaged=int(lost.sum()),recovered=int((broken&a).sum()),newHit=int((a&~natural).sum()),
                flips=int((top[ids,:,:,j]!=top[ids,:,:,reference]).sum())),agg,dict(hit=a.mean((1,2)),loss=lost.mean((1,2))),{}))
    for i,item in enumerate(sub):
        extra.append(dict(code=item['code'],gold=item['gold'],panel=item['part'],top=top[i].tolist(),hits=ok[i].sum((0,1)).tolist()))
    return [('damage',rows),('behavior',hits),('individual',extra)],dict(top=top,pair=delta,damage=E,context=J)
def run(d,store):
    z=field('internal');doc=data()
    tab,raw=compare(z['score'][...,:11].astype(float),ARM,doc)
    chosen={v['code']for v in p55.table('candidates','candidates')};pairs=doc['pairs']
    geo=field('identify','metrics');roster=[]
    for v in p55.table('candidates','eligible'):
        key=v['code'];i=next(i for i,s in enumerate(doc['subjects'])if s['code']==key)
        p=[j for j,s in enumerate(pairs)if i in s['ids']]
        for j,h in enumerate(ARM[:7]):
            g=geo[h+'_mean'][p]
            roster.append(dict(code=key,arm=h,selected=int(key in chosen),n=len(p),same=float((g[:,0,0]>0).mean()*.5+(g[:,1,1]>0).mean()*.5),
                all4=float((g>0).mean()),worst=float(g.min()),raw=geo['r'+h+'_mean'][i,0].tolist(),centered=geo['r'+h+'_mean'][i,1].tolist(),
                natural=raw['top'][i,:,:,0].tolist(),now=raw['top'][i,:,:,j].tolist(),gold=v['gold']))
    for name,values in [*tab,('roster',roster)]:check41(d,name+'.csv',values,store)
    pack(d,'contrast.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC,behavior="Unique natural top across 11 hues. Broken, restored, lost counted per distinct question. Perfect by pair all eight. Damage D=sum square of arm-natural on mean two contexts' centered owner difference normalized by natural energy. G=1-E_arm/E_cut. Context=change in difference under other prefix, residual projection loss separate. hs16 name/last vs suffix restoration in recipient. Selected 17 only for descriptive trace.")
    calc(protocol('readout',spec,['internal','identification','readout'],['internal','identify']),run)
