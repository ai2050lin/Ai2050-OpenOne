"""Natural focus substitution and matched-attention dose comparisons."""
from p4561_impact import *
def run(d,store):
    names,z,top,first=scores('routes');a,k,u,v,new,masks=who()
    ah,y,_,_=scores('heads');require(np.array_equal(z[...,0,:],y[...,0,:]),'native')
    acc,cases=behavior(names,top,first)
    arms=['prefixName','prefixPair','prefixCtrl','prefixTail','prefixBoth','queryName']
    own=dict(perfect=k['good'],unranked=k['good']&new,strict=k['strict'],all=np.ones(334,bool))
    dose=[];rev=[];comp=[];items=[a[j]for j in u]
    for metric,X,Y,sub,groups in [
        ('D',z[u]-z[v],y[u]-y[v],items,masks),
        ('DH',np.diff(z[u]-z[v],axis=2),np.diff(y[u]-y[v],axis=2),items,masks),
        ('H',np.diff(z,axis=2),np.diff(y,axis=2),a,own)]:
        for label,mask in groups.items():
            if label not in ['perfect','unranked','strict','all']:continue
            for meta,i,agg in records(sub,mask):
                for form,s in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                    if label not in ['perfect','unranked'] and form!='both':continue
                    info=dict(**meta,sample=label,metric=metric,form=form)
                    A=X[i,s];F=A[...,0,:]
                    def cost(w):return sq(w).mean((1,2))
                    scale=4*cost(F)
                    for b in ['0','2']:
                        def readarm(arm):return A[...,names.index(arm+b),:]
                        base=cost(Y[i,s,:,ah.index('off'+b)]-F)
                        c,t,r,h=[cost(readarm(key)-F)for key in ['doseCut','doseCtrl','doseSave','doseSaveCtrl']]
                        dose.append(add(dict(**info,block=b),agg,dict(base=base),
                            dict(damage=(c,base),ctrl=(t,base),rescue=(base-r,base),ctrlRescue=(base-h,base),overCut=(c-t,base),overSave=(h-r,base))))
                        if metric=='D':continue
                        def err(key):return cost(readarm(key)+F)
                        def contrast(left,right):return (err(right)-err(left),scale)
                        extra=['nameKV','nameAll','toTail'] if b=='2' else []
                        for key in arms+extra:
                            w=readarm(key);delta=cost(w-F)
                            proj=((F-w)*F).sum(-1).mean((1,2))*2
                            rev.append(add(dict(**info,block=b,arm=key),agg,dict(base=scale),
                                dict(reverse=(scale-err(key),scale),projection=(proj,scale),change=(delta,scale),remaining=(4*cost(w),scale))))
                        resid=readarm('prefixBoth')-readarm('prefixName')-readarm('prefixTail')+F
                        inc=dict(tailName=contrast('prefixTail','prefixName'),pairCtrl=contrast('prefixPair','prefixCtrl'),
                            jointTail=contrast('prefixBoth','prefixTail'),residual=(cost(resid),scale))
                        if b=='2':inc.update(qKV=contrast('queryName','nameKV'),preQ=contrast('prefixName','queryName'),
                            preKV=contrast('prefixName','nameKV'),preTail=contrast('prefixTail','toTail'))
                        else:inc.update({key:(np.zeros_like(scale),scale)for key in ['qKV','preQ','preKV','preTail']})
                        stat=add(dict(**info,block=b),agg,dict(scale=scale),inc)
                        if b=='0':
                            for key in ['qKV','preQ','preKV','preTail']:
                                for tag in ['','Lo','Hi']:stat[key+tag]=''
                        comp.append(stat)
    report(d,store,dict(dose=dose,focus=rev,compare=comp,behavior=acc,cases=cases))
if __name__=='__main__':
    calc(protocol('context',dict(SPEC,method='Preplanned in routes. H leaf focus minus flower focus score, DH difference in H for same hue pairs. G_rev=1-MSE(H_arm+H_F)/(4 MSE(H_F)). B=projection toward -H_F; 1/2 could be collapse. Remaining ratio and displacement reported. D dose uses single-layer baseline cuts. Directional contrast left minus right for G_rev. Zero for B0 Q required. Per-species H vs pairwise DH separate.'),['context','heads','impact'],['heads','routes']),run)
