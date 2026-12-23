"""Partition where the same prefix is read. Compare both inputs in each same-name pair."""
from p4561_impact import *
def run(d,store):
    names,z,top,first=scores('factor');a,k,u,v,new,masks=who()
    acc,cases=behavior(names,top,first);res=[];comp=[];obs=[]
    own=dict(perfect=k['good'],unranked=k['good']&new,strict=k['strict'],all=np.ones(334,bool))
    for metric,mat,items,groups in [('H',z,a,own),('DH',z[u]-z[v],[a[i]for i in u],masks)]:
        for label,mask in groups.items():
            if label not in ['perfect','unranked','strict','all']:continue
            for meta,i,agg in records(items,mask):
                for form,s in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                    if label not in ['perfect','unranked'] and form!='both':continue
                    info=dict(**meta,metric=metric,sample=label,form=form)
                    X=mat[i,s];F=X[...,0,:];target=F[:,:,::-1]
                    delta=target-F
                    def cost(q):return sq(q).mean((1,2))
                    def ip(y):return (delta*y).sum(-1).mean((1,2))
                    scale=cost(delta)
                    for j,key in enumerate(names):
                        A=X[...,j,:]
                        shift=ip(A-F);step=cost(A-F);gain=scale-cost(A-target)
                        require(np.allclose(gain,2*shift-step),'SSE')
                        res.append(add(dict(**info,arm=key),agg,dict(scale=scale),dict(G=(gain,scale),B=(shift,scale),C=(step,scale))))
                    def readkey(q):return X[...,names.index(q),:]
                    for part in ['all','early','mid','late','first20']:
                        N=readkey(part+'Name');T=readkey(part+'Tail')
                        comp.append(add(dict(**info,window=part),agg,dict(base=scale),dict(gainTail=(cost(N-target)-cost(T-target),scale),
                            projTail=(ip(T-N),scale),gainNameOverZero=(scale-cost(N-target),scale))))
                    for arm in ['Name','Tail','Both']:
                        aa,bb,cc=[readkey(t+arm)for t in ['early','mid','late']]
                        cross=readkey('all'+arm)-aa-bb-cc+2*F
                        obs.append(add(dict(**info,arm=arm),agg,dict(base=scale),
                            dict(middleEarly=(cost(aa-target)-cost(bb-target),scale),lateMid=(cost(bb-target)-cost(cc-target),scale),
                            nonadd=(cost(cross),scale))))
    report(d,store,dict(paths=res,compare=comp,timing=obs,behavior=acc,cases=cases))
if __name__=='__main__':
    calc(protocol('bridge',dict(SPEC,method='Factor protocol. Target is opposite focus F per row, not the centered two-focus contrast of stage context. G=1-SSE(test,target)/SSE(original,target), B=projection onto target minus original, C=movement SSE ratio, identity G=2B-C. Contrast tail minus name; timing comparisons for same destination. Both directions. Full-path positive closure is engineered, not evidence of feature sufficiency.'),['bridge','impact','heads'],['factor']),run)
