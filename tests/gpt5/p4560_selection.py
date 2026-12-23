"""Bidirectional mask transfer and channel concentration per B8..19."""
from p4560_measure import *
def run(d,store):
    dat=field('units');s=dat['score'];k=field('kernel');arms=read(D/'units/offline_plan.json')['design']['arms']
    comparisons=dict(aliasAdv=(3,4),ownFocus=(2,5),learnedVsPrior=(7,6),altVsPrior=(3,6))
    result={}
    for ref,label in enumerate(['down','up']):
        v=evaluate(s[:,ref],arms,comparisons,ref)
        result.update({label+'_'+name:rr for name,rr in v.items()})
    a,rows,ix=bank();energy=dat['energy'].astype(float).reshape(12,334,4,8);cover=dat['cover'].reshape(12,334,4,8)
    pred=dat['pred'].astype(float).reshape(12,334,4,3)
    ids=dat['ids'].reshape(12,334,4,6,256)
    cases=[];counts=[];summary=[]
    for sample,mask in [('perfect',k['good']&k['ok']),('bothKnown',k['good']&k['ok']&k['good'][k['wrong']]),('equal',k['equal']&k['good'])]:
        for meta,i,agg in records(a,mask):
            for l in list(range(12))+[12]:
                sel=slice(l,l+1)if l<12 else slice(None)
                v=energy[sel][:,i].sum((0,2)).T
                h=cover[sel][:,i].mean((0,2)).T/256
                target,err,amt=pred[sel][:,i].sum((0,2)).T
                for j,key in enumerate(arms[2:],2):
                    summary.append(add(dict(**meta,sample=sample,block=str(8+l)if l<12 else 'all',arm=key),agg,
                      dict(overlap=h[j],overWrong=h[3]-h[4]),dict(share=(v[j],v[1]),adv=(v[3]-v[4],v[1]),mapG=(target-err,target))))
    for l in range(12):
        hist=np.bincount(ids[l,:,:,0].ravel(),minlength=17408)
        for q in np.argsort(-hist,kind='stable')[:16]:
            counts.append(dict(block=l+8,unit=q,top256=int(hist[q]),n=1336))
        for i,r in enumerate(a):
            if r['code']not in ['CRNI','CROV2','JAMU2','JAOF']:continue
            for t in range(4):
                cases.append(dict(block=l+8,code=r['code'],form=t//2,frame=t%2,own=ids[l,i,t,0,:10].tolist(),
                    alias=ids[l,i,t,1,:10].tolist(),shared=int(cover[l,i,t,3]),wrong=int(cover[l,i,t,4])))
    report(d,store,dict(**result,selection=summary,units=counts,ids=cases))
if __name__=='__main__':
    calc(protocol('selection',dict(SPEC,method='units. down = F to E, up = E to F. Share from squared product delta at last name position. Exposed top-unit frequencies and examples, no specific single unit accepted. Equal count, not dose. KRR error supervised by other families only.'),['selection','measure'],['units','kernel']),run)
