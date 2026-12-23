"""Layer-relative causal effects, paired contrasts, reversible recovery, and side effects."""
from p4561_heads import *
def plans():
    result=[]
    for b,off,sets in [('0',1,['H14','H10','pair','ctrl']),('2',2,['H19','H16','pair','ctrl']),('02',3,['pair','ctrl'])]:
        for item in sets:result.append((b,off,item,'cut'+b+'_'+item,'save'+b+'_'+item))
    return result
def who():
    a,rows=inputs();k=kernel();U,V=k['u'],k['v'];good=k['good']
    unranked=~np.isin(np.arange(len(a)),list(oldpairs()))
    masks=dict(perfect=good[U]&good[V],unranked=good[U]&good[V]&unranked[U]&unranked[V],
        plain=good[U]&good[V]&k['plain'],all=np.ones(len(U),bool),other=~(good[U]&good[V]))
    require([int(masks[j].sum())for j in ['perfect','unranked','plain']]==[853,172,351],'samples')
    return a,k,U,V,unranked,masks
def armnames(stage):
    return p60.read(D/stage/'offline_plan.json')['design']['arms']
def scores(stage):
    names=armnames(stage);s=field(stage)['score'];y=s.reshape(334,2,2,len(names),15)
    z=center(y[...,:11].astype(float));top=classify(y[...,:11]);first=np.full_like(top,-1)
    for h,ids in enumerate(p60.read(D/stage/'offline_plan.json')['choices']):
        first[np.isin(y[...,11],ids)&(y[...,13]>y[...,14])]=h
    return names,z,top,first
def behavior(arms,top,first):
    a,k,U,V,new,masks=who()
    gold=np.array([v['gold']for v in a]);hits=[];cases=[]
    for fmt,pick in [('palette',top),('first',first)]:
        ok=pick==gold[:,None,None,None]
        for label,mask in [('all',np.ones(334,bool)),('perfect',k['good']),('unranked',new&k['good']),('strict',k['strict']),('stable',k['stable'])]:
            f=ok[mask,...,0];g=ok[mask]
            for i,key in enumerate(arms):
                x=g[...,i];lost=f&~x
                hits.append(dict(scope=label,format=fmt,arm=key,n=len(f),correct=int(x.sum()),all4=int(x.all((1,2)).sum()),lost=int(lost.sum()),
                    gained=int((x&~f).sum()),taxLost=int(lost[:,0].sum()),altLost=int(lost[:,1].sum()),focusChanged=int((pick[mask,:,0,i]!=pick[mask,:,1,i]).sum())))
    for j,v in enumerate(a):
        if not k['stable'][j]and v['code']not in ['CROV2','JAMU2','JAOF','SAAI','SAST6','SASI6']:continue
        for i,key in enumerate(arms):
            cases.append(dict(code=v['code'],arm=key,gold=gold[j],palette=top[j,...,i].ravel().tolist(),first=first[j,...,i].ravel().tolist()))
    return hits,cases
def run(d,store):
    names,z,top,first=scores('heads');a,k,u,v,new,masks=who()
    out=[];intx=[];rescue=[];head=[]
    acc,cases=behavior(names,top,first)
    data=field('heads');power=data['head'].astype(float).reshape(2,len(a),4,40,2).mean(2)
    for l in (0,2):
        for h in range(40):
            energy,mass=power[l//2,: ,h].T
            head.append(dict(layer=l,head=h,power=energy.mean(),mass=mass.mean(),share=energy.sum()/power[l//2,:,:,0].sum(),rank=ranks()[l].index(h)+1))
    truth=np.array([v['gold']for v in a])[:,None,None];ok=top==truth[...,None];f=ok[...,0]
    for b,off,key,cut,save in plans():
        for label,mask in [('all',np.ones(len(a),bool)),('perfect',k['good']),('unranked',k['good']&new)]:
            fail=(f&~ok[...,off])[mask];ret=ok[mask,...,names.index(save)]
            killed=ok[mask,...,names.index(cut)]
            rescue.append(dict(layer=b,unit=key,scope=label,n=mask.sum(),damaged=int(fail.sum()),recovered=int((fail&ret).sum()),
                collateral=int((~fail&f[mask]&~ret).sum()),lost=int((f[mask]&~killed).sum())))
    for metric,X,items,groups in [
         ('D',z[u]-z[v],[a[i]for i in u],masks),
         ('DH',np.diff(z[u]-z[v],axis=2),[a[i]for i in u],masks),
         ('H',np.diff(z,axis=2),a,dict(perfect=k['good'],unranked=k['good']&new,all=np.ones(len(a),bool)))]:
        q=X-X[:,:,:,0:1];loss=sq(q)
        for label,mask in groups.items():
            for meta,i,agg in records(items,mask):
                for form,s in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                    if label not in ['perfect','unranked']and form!='both':continue
                    info=dict(**meta,sample=label,metric=metric,form=form)
                    e=loss[i,:,s].mean((1,2)).T
                    for b,off,key,cut,save in plans():
                        ci=names.index(cut);si=names.index(save);ctrl=names.index('cut'+b+'_ctrl');sc=names.index('save'+b+'_ctrl')
                        base=e[off]
                        out.append(add(dict(**info,layer=b,unit=key),agg,dict(base=base),
                            dict(damage=(e[ci],base),rescue=(base-e[si],base),overCut=(e[ci]-e[ctrl],base),overSave=(e[sc]-e[si],base))))
                    if form!='both' or label not in ['perfect','unranked']:continue
                    for b,off,left,right in [('0',1,'0_H14','0_H10'),('2',2,'2_H19','2_H16'),('02',3,'0_pair','2_pair')]:
                        j=names.index('cut'+b+'_pair');h=names.index('cut'+left);t=names.index('cut'+right)
                        r=sq(q[i,:,s,j]-q[i,:,s,h]-q[i,:,s,t]).mean((1,2))
                        intx.append(add(dict(**info,layer=b),agg,dict(singleA=e[h],singleB=e[t],joint=e[j]),
                            dict(nonadd=(r,e[off]),jointExcess=(e[j]-e[h]-e[t],e[off]))))
    report(d,store,dict(paths=out,interact=intx,rescue=rescue,head=head,behavior=acc,cases=cases))
if __name__=='__main__':
    calc(protocol('effects',dict(SPEC,method='D species contrast. H within-name flower vs leaf difference, DH paired species differences in H. Damage SSE toward F divided by whole block cut SSE, rescue one minus residual SSE relative to whole cut. Interaction term nonadd is squared residual of vector additivity, jointExcess on squared loss can include inner products. Nominations out based on all 83 P4560 pairs. First full-vocab requires unique top token.'),['effects','heads'],['heads']),run)
