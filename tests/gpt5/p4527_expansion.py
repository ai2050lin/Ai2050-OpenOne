"""Frozen identification against a larger catalog, plus cross-panel behavioral intersection."""
import p4524_base
from p4527_background import *
from p4527_behavior import obs27
from p4526_repanel import slice26
E27=R27/'expansion'
def bank27(q):
    train=bundle27('train');m=bundle27('fresh');h=bundle27('old')
    a,z,ix,_,_,tr,te=data21()
    older=[]
    for j in te:
        v=a['a'][j]
        strong=not(v['clash'] or v['weak']) and (v['dominant']or v['multi'])
        older.append(dict(code=v['code'],taxon=v['taxon'],alias=v['common'],kind='common',family=v['family'],genus=v['genus'],
            color=inv.HUES[v['gold']],strong=str(bool(strong)),moderate=str(bool(strong)),cross=str(bool(v['cross'] and strong))))
    logical=ix[te][:,:,[2,4]].ravel()
    prev=slice26(a,logical)
    need(np.array_equal(z[logical],prev),'reference alignment')
    oldTop=winner15(prev.reshape(453,2,2,16),q)
    rows=m['a']+h['a']+older
    n=len(rows);need(n==1776 and len(set(v['code']for v in rows))==n,'bank ids')
    need(not {v['family']for v in train['a']}&{v['family']for v in rows},'development')
    X=dict(a=rows,seq=seqs27(rows))
    full=np.concatenate([obs27(m,q)[1],obs27(h,q)[1],oldTop])
    correct=(full==np.array([inv.HUES.index(v['color']) for v in rows])[:,None,None]).all((1,2))
    def get(l,p):
        hold=B17(slice26(a,logical,l)[:,p]).astype(float).reshape(453,2,2,-1)
        return np.concatenate([state27(r,l,p)for r in (m,h)]+[hold])
    return X,train,correct,get

def expand27(q,log):
    m,t,correct,get=bank27(q);n=len(correct)
    methods=['chars','lexical','combined']
    co=np.load(M27/'local/panel.npz')['coeff'][[METHODS27.index(k)for k in methods]]
    R=np.zeros((3,2,n,n));ids=np.arange(n);prev=np.load(B27/'local/panel.npz')
    r=m['a'];cohort=np.array(['fresh']*895+['p25']*428+['p16']*453)
    x,y=lex27(m,0),lex27(m,1);a,b=lex27(t,0),lex27(t,1)
    for k,name in enumerate(LEX27):
        U=kernel27(x[name],y[name])
        U-=kernel27(x[name],b[name]).mean(1)[:,None]
        U-=kernel27(y[name],a[name]).mean(1)[None,:]
        for g in np.flatnonzero(co[:,k]):R[g]+=co[g,k]*U
    log('lexical',1,9)
    for k,(tag,l,p)in enumerate(SITES27):
        X=unit23(get(l,p));mu=unit23(state27(t,l,p)).mean(0)
        for o in (0,1):
            u=X[:,0,o];v=X[:,1,1-o]
            R[2,o]+=co[2,k+len(LEX27)]*(u@v.T-(u@mu[1,1-o])[:,None]-(v@mu[0,o])[None,:])
        log(tag,2+k,9)
    old={v['code']:v for v in ref15()}
    exposure=dict(known=sum(v['code']in old for v in r[:895]),past=sum(bool(old.get(v['code'],{}).get('past'))for v in r[:895]))
    cases=[];rows=[];data=dict(correct=correct,cohort=cohort)
    pairs,masks,margin=mask27(r,m['seq'],prev27())
    i,j=pairs.T;data['pairs']=pairs
    # Keep prior common name collisions flagged. Raw catalog lookup does not delete any difficult rival.
    clean=masks['clean']
    safe=np.array([not old.get(v['code'],{}).get('clash',[]) for v in r])
    ok=correct[i]&correct[j];eligible=clean&safe[i]&safe[j]
    tagList={'all':clean,'fresh':clean&(j<895),'bridge':eligible&(cohort[i]!=cohort[j]),'safe':eligible,
             'strong':eligible&masks['strong'],'cross':eligible&masks['cross'],'freshStrong':masks['strong']&(j<895),
             'weak':eligible&masks['weak'],'strongBridge':eligible&(cohort[i]!=cohort[j])&masks['strong']}
    for key,mask in tagList.items():
        for flag in ('same','different'):
            z=mask&masks[flag];data[key+'_'+flag]=z
    report={}
    for k,method in enumerate(methods):
        V=R[k];rank=np.stack([rank27(w)for w in V])
        small=np.stack([rank27(w[:895,:895])for w in V])
        need(np.array_equal(small,prev[method+'_rank']),'same roster transfer '+method)
        need((rank[:,:895]>=small).all(),'subset ranking')
        orders=(rank==1).all((0,2));base=(small==1).all((0,2));pairHit=orders[i]&orders[j]
        report[method]=dict(small=int(base.sum()),retained=int(orders[:895].sum()),old25=int(orders[895:1323].sum()),
         old16=int(orders[1323:].sum()),all=int(orders.sum()),stable=int((orders&correct).sum()),freshStable=int((orders[:895]&correct[:895]).sum()))
        data[method+'_rank']=rank
        for key in tagList:
            for flag in ('same','different'):
                mask=data[key+'_'+flag]
                counts=count27(r,pairs[mask])
                rows.append(dict(method=method,scope=key,relation=flag,**counts,reference8=int((mask&ok).sum()),
                   identity8=int((mask&pairHit).sum()),joint=int((mask&pairHit&ok).sum()),jointGenera=count27(r,pairs[mask&pairHit&ok])['genera']))
        for u,v in enumerate(r):
            cases.append(dict(method=method,source=cohort[u],code=v['code'],taxon=v['taxon'],alias=v['alias'],color=v['color'],
                family=v['family'],genus=v['genus'],strong=v['strong'],correct=correct[u],safe=safe[u],priorWorst=int(small[:,u].max())if u<895 else '',
                worst=int(rank[:,u].max()),success=orders[u],bestNP=r[V[0,u].argmax()]['alias']))
        log(method,7+k,9)
    archive20(E27,**data)
    return dict(report=report,prior=exposure,
        limit='Post hoc candidate expansion. Older panels exposed. Strong P4516 requires no clash, no minority or ties and either dominant or multiple sources. P4516 not random. All rivals included. Matched pairs require common names and no shared cross-register token. No training family in bank. Strong cross-archive pairs still share data sources. Not counterfactual edit results.'),cases,rows
if __name__=='__main__':
    stage27(E27,expand27,'Post hoc. Increase rivals from 895 to 1776 by adding all 428 held P4526 and 453 P4516 forms 2,4 on same snapshot. Training bias estimated from same 155 only. No changes to coefficients. Require exact original ranking on 895 slice. Report intersection with behavior for same-color and different-color pairs separately and prior coverage. Never use the extra panels to fit the scorer.',[G27,B27,I27,V27],['p4527_capture.py','p4527_mechanism.py','p4527_identity.py','p4527_behavior.py','p4527_background.py','p4527_competition.py','p4526_repanel.py','p4516_data.py'])
