"""Lock P4534 predictors. Score the actual leading non-reference and whether it wins."""
import p4524_base
from p4535_base import *
from p4534_contrast import weight34,agg34
DETAIL35=dict(primary='Primary 4308 pairs. All four cells within one held view (two plants x two orders) must predict (1) top non-reference group and (2) whether reference beats it. Count group ties as failures. Also score winner, top non-reference only, 2nd plant color is irrelevant to prediction; third hue outcomes exclude both references after scoring. Labels only used in evaluation. Always report same-hue, audited strong, unseen-name natural-control and same-name order transfer. Unconditional by design, not full word.',
 controls='P4534 pooled vs lexical, source output fit, constant, carry, cell prior plus dev shift, pair-excluded mean source of other same genus (or development prior if none). Swap the two source plants as diagnostic for identity. Nontrivial strata require >=20 genera 10 families and report whole-family draws, old data only.')
def event35(V,gold):
    # [pair, member, target, order, hue]
    z=V.copy(); actual=np.take_along_axis(z,gold[:,:,None,None,None],axis=-1)[...,0]
    np.put_along_axis(z,gold[:,:,None,None,None],-np.inf,axis=4)
    who=z.argmax(-1);two=np.partition(z,-2,axis=-1)[...,-2:]
    gap=actual-two[...,1]
    valid=(two[...,1]>two[...,0]+1e-7)&(abs(gap)>1e-7)
    return who,gap,valid
def transfer35(q,log):
    m=panel28(M34);x=panel28(E34)['Y'];p=panel28(F34)
    rec=readcsv16(M31);r={v['code']:v for v in readcsv16(U35)}
    use=m['scope_primary']|m['scope_same'];pair=m['pair'][use];i,j=pair.T;gold=m['gold'][pair];N=len(i)
    gen,idx,counts=np.unique(m['gen'],return_inverse=True,return_counts=True)
    need((idx[i]==idx[j]).all()and not m['dev'][pair].any(),'held members')
    dev=x[m['eligible']].mean(0);sumx=np.zeros((len(gen),2,2,11));np.add.at(sumx,idx,x)
    size=counts[idx[i]]-2
    other=(sumx[idx[i]]-x[i]-x[j])/np.maximum(size,1)[:,None,None,None]
    other[size==0]=dev
    prior=dev-dev[::-1]
    preds={k:p[k][:,:,0][pair]for k in ['pooled','constant','letters','output','carry','embed']}
    preds.update(adjusted=x[pair][:,:,::-1]+prior,neighbor=np.repeat((other[:,::-1]+prior)[:,None],2,axis=1),
        reverse=x[pair][:,:,:,::-1],swapped=x[pair][:,::-1,::-1],swappedPooled=preds['pooled'][:,::-1])
    require=lambda a,s:need(bool(a),s)
    require(np.max(abs(preds['carry']-x[pair][:,:,::-1]))<1e-8,'source')
    true,gap,valid=event35(x[pair],gold)
    primary=m['scope_primary'][use]
    def grade(v,key):
        z=r.get(v['code'])
        return bool(z and z['taxon']==v['taxon'] and z['color']==v['color'] and z[key]=='True'
                 and z['altConflict']=='False' and z['partConflict']=='False')
    def both(key):return np.array([grade(v,key)for v in rec])[pair].all(1)
    scopes=dict(primary=primary,same=~primary,neighbors=primary&(size>=2),strong=primary&both('strong'),conservative=primary&both('conservative'))
    fields=['cellRival','cellWin','cellJoint','pairRival','pairWin','joint','mae']
    events={};pan=dict(pair=pair,gold=gold,true=true,gap=gap,valid=valid,**scopes)
    for k,V in preds.items():
        a,b,ok=event35(V,gold)
        rival=(a==true)&valid&ok;win=(b*gap>0)&valid&ok;both0=rival&win
        parts=[w.mean((1,3))for w in [rival,win,both0]]+[w.all((1,3))for w in [rival,win,both0]]
        events[k]=np.stack(parts+[abs(b-gap).mean((1,3))],2)
        pan[k+'Rival']=a;pan[k+'Margin']=b;pan[k+'Valid']=ok
    log('profiles',1,3)
    cases=[];rows=[]
    for scope,sub in scopes.items():
        if not sub.any():continue
        mask=use.copy();mask[use]=sub;I,W=weight34(m,mask)
        G={k:agg34(z[sub],I)for k,z in events.items()};nf=len(set(m['family'][i[sub]]))
        for h,t in enumerate(['taxon','alias']):
            for k,V in G.items():
                stat=W@V[:,h];z=events[k][sub,h]
                delta=W@(G['pooled'][:,h]-V[:,h])
                row=dict(scope=scope,held=t,method=k,n=len(I),genera=len(V),families=nf,hits=int(z[:,5].sum()))
                for v,field in enumerate(fields):row[field]=float(stat[0,v])
                ci21(row,'joint',stat[:,5]);ci21(row,'pooledGain',delta[:,5])
                ci21(row,'cellGain',delta[:,2]);rows.append(row)
            for k,ctrl in [('carry','swapped'),('pooled','swappedPooled'),('adjusted','neighbor')]:
                diff=W@(G[k][:,h]-G[ctrl][:,h])
                row=dict(scope=scope,held=t,method=k,ctrl=ctrl,n=len(I),genera=W.shape[1],families=nf)
                for jj,field in enumerate(fields):ci21(row,field,diff[:,jj])
                cases.append(row)
    log('controls',2,3)
    archive20(T35,**pan)
    names=['taxon','alias'];out={}
    for t,key in enumerate(names):
        V=true[primary,:,t];g=gap[primary,:,t];v=valid[primary,:,t];own=gold[primary];opponent=own[:,::-1,None]
        bad=(g<0)&v;third=bad&(V!=opponent)
        out[key]=dict(total=int(v.size),invalid=int((~v).sum()),loss=int(bad.sum()),third=int(third.sum()),
            hits={k:int(((pan[k+'Rival'][primary,:,t]==V)&(pan[k+'Margin'][primary,:,t]<0)&pan[k+'Valid'][primary,:,t]&third).sum())for k in preds})
    log('third',3,3)
    return dict(scopes={k:int(v.sum())for k,v in scopes.items()},third=out,
            limit='Third-color mistakes count pair-cell occurrences, not distinct plants. Duplicate plants may face different paired colors. All benefit estimates equal genus, whole-family resampling; same-name reversal sees held scores and is a privileged diagnostic only.'),cases,rows
if __name__=='__main__':stage35(T35,transfer35,DETAIL35,[U35,A35],['p4534_contrast.py','p4534_prediction.py','p4534_behavior.py'])
