"""Does a clean terminal donor distinguish a correct alias from another same-color species?"""
from p4561_impact import *
def masks61(k):
    known=k['good']&k['ok']&k['good'][k['wrong']]
    return dict(known=known,equal=known&k['equal'],strict=known&k['strict'],tiny=known&k['strict']&k['equal'])
def run(d,store):
    names,z,top,first=scores('donor');a,k,u,v,new,_=who()
    acc,cases=behavior(names,top,first);sub=masks61(k)
    require([m.sum()for m in sub.values()]==[210,66,33,7],'matched donors')
    rows=[];effect=[];methods=[]
    gold=np.array([v['gold']for v in a]);hit=top==gold[:,None,None,None]
    for label,mask in sub.items():
        for meta,i,agg in records(a,mask):
            require(hit[i,:,:,0].all(),'eligible')
            target=hit[i,:,:,1]
            for j,name in enumerate(names):
                y=hit[i,:,:,j]
                rows.append(dict(**meta,sample=label,arm=name,hit=int(y.sum()),failed=int((~target).sum()),
                        saved=int((~target&y).sum()),newLost=int((target&~y).sum()),all4=int(y.all((1,2)).sum())))
            for form,s in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                for metric,X in [('score',z),('H',np.diff(z,axis=2))]:
                    info=dict(**meta,sample=label,metric=metric,form=form)
                    Y=X[i,s];err=sq(Y-Y[:,:,:,0:1]).mean((1,2)).T
                    def e(tag):return err[names.index(tag)]
                    for j,key in enumerate(names):
                        effect.append(add(dict(**info,arm=key),agg,dict(base=err[1]),dict(G=(err[1]-err[j],err[1]))))
                    for side in ['02','0','2']:
                        pairs=[('own','wrong'),('alt','wrongAlt'),('own','alt')]
                        if side=='02':pairs.extend([('frame','wrongFrame'),('altFrame','wrongAltFrame'),('own','frame'),('alt','altFrame')])
                        for left,right in pairs:
                            methods.append(add(dict(**info,block=side,left=left,right=right),agg,dict(base=err[1]),dict(gap=(e(right+side)-e(left+side),err[1]))))
    report(d,store,dict(paths=effect,advantages=methods,recovery=rows,behavior=acc,cases=cases))
if __name__=='__main__':
    calc(protocol('support',dict(SPEC,method='Donor protocol. Compare centered 11-score vectors vs clean F per owner with block off02 denominator. H context diff. True donor advantages paired. Both directions. Tiny intersection descriptive only.'),['support','impact','heads'],['heads','donor']),run)
