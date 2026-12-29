"""Offline registered P4743 contrasts. Group-level resampling, fixed training predictions."""
from p4743_predict import *
from tools.power_analysis import check_phase
from pathlib import Path
import json
def mse(x):return dot(center(x),center(x))/5
def win(x):return x.argmax(1)
def avg(x):return x.reshape(368,16,*x.shape[1:]).mean(1)
def auc(y,x):
    if not y.any()or y.all():return None
    return float(.5+.5*np.sign(x[y,None]-x[None,~y]).mean())
def boot(z):
    v=avg(z)
    rng=np.random.default_rng(4743)
    sims=(v[rng.integers(0,96,(10000,96))].sum(1)+v[rng.integers(96,368,(10000,272))].sum(1))/368
    lo,hi=np.quantile(sims,[.025/12,1-.025/12])
    return dict(mean=v.mean(),lo=lo,hi=hi,passed=bool(lo>0),better=int((v>0).sum()))
def dataset(tag):
    d=R/tag;doc=read(R/f'{tag}.json')
    for key,val in read(d/'done.json').items():assert sha(d/key)==val,key
    assert sha(d/'early.npz')==read(d/'early.json')['sha']
    score=np.load(d/'scores.npz');raw=score['logits'].astype(float)
    L=dict(zip(read(d/'arms.json'),center(raw)))
    assert len(L)==28 and np.isfinite(raw).all()
    return doc,L,np.load(d/'early.npz'),score
def masks(tag,doc,L,score):
    rows=doc['rows'];y=np.array([r['gold']for r in rows])
    correct=win(L['free_own'])==y
    hit=(score['tokens'][1,:,0]==np.array(doc['cols'])[:11,0][y])
    def allof(v,n=16):return np.array(v).reshape(-1,n).all(1).repeat(n)
    def lex(r):return {r['ids'][j]for j in r['N']}
    clean=allof([all(not lex(r)&lex(rows[i^t])for t in [2,6,10,14])for i,r in enumerate(rows)])
    eq=allof([len(r['N'])==len(rows[i^4]['N'])==len(rows[i^8]['N'])for i,r in enumerate(rows)])
    fam=allof([r['family']==rows[i^4]['family']==rows[i^8]['family']for i,r in enumerate(rows)])
    plant=np.array([r['domain']=='plant'for r in rows])
    gs=read(R/'groups.json')
    genus=np.repeat([len(set(x['sub']for x in g))==1 for g in gs],16)
    qual=allof(correct)
    return dict(all=y>=0,daily=~plant,plant=plant,clean=clean,eq=eq,fam=fam,cleanEq=clean&eq,
           plantGenus=genus&plant,plantOther=(~genus)&plant,dailySame=genus&~plant,plantOld=np.repeat([all(x['score']==3 for x in g)for g in gs],16),
           ownPair=allof(correct,8),ownGroup=qual,ownDaily=qual&~plant,ownPlant=qual&plant,
           ownFree=allof(hit),ownClean=qual&clean),correct,hit
def prediction(v,y,m):
    loss=((v-y)**2)[m].mean(0);g=2*v[:,1]-v[:,2];r=2*y[:,1]-y[:,2]
    pred=avg(g)[m[::16]];true=avg(r)[m[::16]]
    ok=pred>0;yes=true>0
    return dict(cos=loss[0],p=loss[1],e=loss[2],baseline=loss[3],gain=((g-r)[m]**2).mean(),
            n=len(ok),positives=int(yes.sum()),calls=int(ok.sum()),tp=int((ok&yes).sum()),accuracy=(ok==yes).mean(),auc=auc(yes,pred),
            appliedGain=(true*ok).mean(),always=true.mean(),oracle=np.maximum(true,0).mean())
def score(tag):
    doc,L,e,scores=dataset(tag);masks0,hit,free=masks(tag,doc,L,scores)
    d=R/tag;n=len(hit);assert n==5888
    nat=L['free_own'];base=L['free_omit'];a=nat-base
    true=response(a,L['free_alias']-base)
    E={k:mse(w-nat)for k,w in L.items()}
    assert max(abs(E['free_omit']-E['free_alias']-(2*true[:,1]-true[:,2])))<1e-6
    err=lambda key:(e[key]-true)**2
    diff=err('lex')-err('hs14')
    C={k:boot(E['free_'+k]-E['free_alias'])for k in ['omit','reverse','third']}
    C['independent']=boot((E['free_ind']+E['free_indrev'])/2-E['free_alias'])
    gate=(E['free_third']-E['free_alias'])-(E['g_third']-E['g_alias'])
    main=dict(cos=boot(diff[:,0]),energy=boot(diff[:,2]),rescue=min(C.values(),key=lambda a:a['lo']),gate=boot(gate))
    stats=dict(main=main,controls=C,weakest=min(C,key=lambda k:C[k]['lo']),power=check_phase(.2,368,1,.05/12),
               audit=read(d/'audit.json'),trainSize=(e['trainMask'].sum(1)//8).tolist(),hit=int(hit.sum()),free=int(free.sum()),
               names=int(hit.reshape(-1,4).all(1).sum()),n=n)
    pred={};detail={};branches={};actions={};samples={}
    for subset,m in masks0.items():
        if not m.any():continue
        den=E['free_omit'][m].mean()
        if subset in ('all','daily','plant','ownGroup','plantGenus','plantOld','dailySame'):
            pred[subset]={k:prediction(e[k],true,m)for k in ['lex','hs0','hs8','hs14']}
        fields=['free_alias','free_reverse','free_third','free_half','g_alias','g_third','first_alias','last_alias','u_alias','both_alias']
        costs={k:1-E[k][m].mean()/den for k in fields}
        costs['ind']=1-(E['free_ind'][m]+E['free_indrev'][m]).mean()/(2*den)
        rows=np.where(m)[0]
        def nwin(k):return int((win(L[k])[m]==win(nat)[m]).sum())
        detail[subset]=dict(rows=len(rows),base=den,**costs,omitWin=nwin('free_omit'),aliasWin=nwin('free_alias'),gateWin=nwin('g_alias'))
        if subset not in ('all','daily','plant','ownGroup','plantGenus','plantOld','dailySame'):continue
        branches[subset]={}
        for key in ['free','first','last','g','u','both']:
            b=L[key+'_alias']-L[key+'_omit'];y=response(a,b)[m];a1=L[key+'_own']-L[key+'_omit']
            within=1-mse((a1-b)[m]).mean()/mse(a1[m]).mean()
            branches[subset][key]=dict(cos=y[:,0].mean(),p=y[:,1].mean()/den,energy=y[:,2].mean()/den,skill=costs[key+'_alias'],within=within,
                               self=1-E[key+'_own'][m].mean()/den)
        actions[subset]={}
        for key in ['free_alias','free_third','free_half','g_alias','both_alias','free_omit']:
            w=win(nat)[m];v=win(L[key])[m];b=win(base)[m]
            pair=np.argsort(nat[m])[:,-2:];pr=np.argsort(L[key][m])[:,-2:]
            actions[subset][key]=dict(n=len(w),wins=int((v==w).sum()),fix=int(((v==w)&(b!=w)).sum()),harm=int(((v!=w)&(b==w)).sum()),
                     top2=int((pair==pr).all(1).sum()),swap=int((pair[:,::-1]==pr).all(1).sum()),other=int((v[:,None]!=pair).all(1).sum()))
    for i in [0,2,4,6,8,10,12,14]:
        samples[str(i)]=dict(actual=true[i].tolist(),pred=e['hs14'][i].tolist(),
                     raw={k:v[i].tolist()for k,v in zip(read(d/'arms.json'),scores['logits'])},mse={k:v[i]for k,v in E.items()})
    stats.update(pred=pred,details=detail,branches=branches,actions=actions,samples=samples)
    stats['gateOwn']=boot((E['free_third']-E['free_alias'])-(mse(L['g_third']-L['g_own'])-mse(L['g_alias']-L['g_own'])))
    stats['conditional']={}
    for name in ['daily','plant','all']:
        m=masks0[name]
        stats['conditional'][name]={}
        for k in ['hs0','hs8','hs14']:
            # pair-direction cosine; embedding uses name mean (last token constant)
            raw=e['geo'+k][:,0 if k=='hs0'else 20]
            z=avg(raw)[m[::16]]
            obs=avg(2*true[:,1]-true[:,2])[m[::16]]
            stats['conditional'][name][k]=dict(geometryAUC=auc(obs>0,z),acc=float(((obs>0)==(z>.5)).mean()))
    write(R/f'{tag}_metrics.json',stats)
    print(tag,main,stats['weakest'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
