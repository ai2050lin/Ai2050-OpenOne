"""Frozen P4465 metrics. Point errors and high-risk object coverage have different gates."""
from p4465_trial import np,p,D,read,r,u,j,need,src,SCALES,ARMS,METHODS,HUES,rms,file_sha,f64
from p4465_rank import baseline,subsets,unpack
from p4462_run import center,gap
def load(path):
    with np.load(path) as f:return dict(f)
def rm(y,mask):return rms(y[mask])
def frac(a,b):return float(a/b) if b else None
def err(a,b):
    return np.mean((center(a)-center(b))**2,axis=1)
def count(mask):return int(mask.sum())
def losses(y,ref,scope,ranks):
    lost=(y!=ref)&scope
    unique=np.unique(np.flatnonzero(lost)//16)
    hits=count(lost[ranks['rows']])
    found=len(set(ranks['species'])&set(unique))
    return dict(lost=count(lost),lost_species=len(unique),shortlist=len(ranks['rows']),species_shortlist=len(ranks['species']),
        hit=hits,hit_species=found,recall=frac(hits,count(lost)),recall_species=frac(found,len(unique)))
def compare(errors,mask,fam):
    refs=['base','flat','scalar','direct']
    winner=min(refs,key=lambda k:errors[k][mask].mean())
    bad=errors['full'][mask]
    families,ind=np.unique(fam[mask],return_inverse=True)
    nf=len(families)
    w=np.random.default_rng(4465).multinomial(nf,np.ones(nf)/nf,2000)
    total=np.column_stack([np.bincount(ind,weights=errors[k][mask]) for k in refs+['full']])
    s=w@total
    ref=s[:,:-1].min(1)
    need((ref>0).all(),'resample effect')
    gain=1-np.sqrt(s[:,-1]/ref)
    lo,hi=np.quantile(gain,[.025,.975]).tolist()
    imp=float(1-np.sqrt(bad.mean()/errors[winner][mask].mean()))
    return dict(best=winner,gain=imp,lo=lo,hi=hi,families=nf,last_gain=float(1-np.sqrt(bad.mean()/errors['last'][mask].mean())))
def precedent(q,forecast):
    idx=np.array(read(j.D/'selection.json')['indices'])
    groups=np.array(read(j.D/'selection.json')['groups'])
    with np.load(j.D/'unit.npz') as f:obs=np.column_stack([f['scores'][:,11:15],f['raw']])
    actual,truth=unpack(obs,q)
    base,b=unpack(forecast['base'][idx],q)
    out=[]
    for key in ['oldDirect','oldEnd']:
        y,v=unpack(forecast[key],q)
        for group in ['alias','species','all']:
            sub=groups==group if group!='all' else groups!=''
            out.append(dict(method=key,subset=group,n=count(sub),relative=frac(rm(center(v)-center(truth),sub),
                  rm(center(truth)-center(b),sub)),M=rm(gap(v)-gap(truth),sub),
                  harm=count((actual!=base)&sub),forecast=count((y!=base)&sub),
                  hit=count((actual!=base)&(y!=base)&sub),right=count((actual!=base)&(y==actual)&(y>=0)&sub)))
    rows=[]
    for i,x in enumerate(idx):
        row=dict(case_id=groups[i]+'_'+q['cases'][x]['case_id'],index=int(x),base=HUES[base[i]],truth=HUES[actual[i]] if actual[i]>=0 else 'other',
              margin=float(gap(truth[i:i+1])[0]))
        for k in ['oldDirect','oldEnd']:
            z,v=unpack(forecast[k][i:i+1],q)
            row[k]=HUES[z[0]] if z[0]>=0 else 'other'
            row[k+'_M']=float(gap(v)[0])
        rows.append(row)
    src.write_csv(D/'old_cases.csv',rows)
    src.write_csv(D/'old_summary.csv',out)
    return out
def score(q,s,first):
    seal=read(D/'seal_before.json')['hashes']
    need(all(file_sha(p.D/k)==v for k,v in seal.items()),'forecast changed')
    observed=load(D/'observed.npz');pred=load(p.D/'prediction.npz')
    rank=read(p.D/'risk.json')
    need(np.array_equal(pred['base'],observed['base']),'natural')
    items=q['cases']
    ref=np.array([x['gold'] for x in items])
    fam=np.array([x['family'] for x in items])
    support=baseline(q)
    masks=subsets(q,s)
    main=masks['main']
    base,b=unpack(pred['base'],q)
    table=[dict(**{k:x[k] for k in ['case_id','symbol','family','noun','stage','name','order','field','form']},
        ref=HUES[ref[i]],strict=bool(support[i]),held=bool(masks['held'][i]),base=HUES[base[i]] if base[i]>=0 else 'other',
        M=float(gap(b[i:i+1])[0])) for i,x in enumerate(items)]
    rows=[];results={};actuals={}
    for arm in ARMS:
        actual,y=unpack(observed[arm],q)
        actuals[arm]=(actual,y)
        risks={};errors={};forecast={}
        for meth in (['base']+METHODS if arm in SCALES else ['base','full']):
            name='base' if meth=='base' else arm+'_'+meth
            z,v=unpack(pred[name],q)
            forecast[meth]=(z,v)
            errors[meth]=err(y,v)
            for group,mask in masks.items():
                cohort=mask&support
                li=losses(actual,ref,cohort,rank[name][group])
                predloss=(z!=ref)&cohort
                row=dict(arm=arm,method=meth,group=group,n=count(mask),eligible=count(cohort),**li,
                    predicted=count(predloss),recalled=count(predloss&(actual!=ref)),
                    predicted_exact=count(predloss&(actual!=ref)&(actual==z)&(actual>=0)),
                    effect=rm(center(y)-center(b),mask),rmse=rm(center(y)-center(v),mask),
                    relative=frac(rm(center(y)-center(v),mask),rm(center(y)-center(b),mask)),
                    M_effect=rm(gap(y)-gap(b),mask),M_error=rm(gap(y)-gap(v),mask),
                    raw_error=rm(observed[arm][:,4:].astype(float)-pred[name][:,4:],mask),
                    hue_agree=count(mask&(z==actual)&(z>=0)),unchanged=count(mask&(actual==base)&(base>=0)),
                    white_before=count(mask&(base==9)),white_after=count(mask&(actual==9)),
                    correct_before=count(mask&(base==ref)),correct_after=count(mask&(actual==ref)))
                rows.append(row)
                if meth=='full':risks[group]=row
        stats=dict()
        if arm in SCALES:
            stats=compare(errors,main,fam)
            positive=all(errors['full'][masks[k]].sum()<min(errors[m][masks[k]].sum() for m in ['base','flat','scalar','direct']) for k in ['NP','PN'])
            stats.update(order_positive=bool(positive),score_pass=bool(positive and risks['main']['relative']<=.35 and stats['gain']>=.10 and stats['lo']>0))
        t0=risks['main']
        stats.update(relative=t0['relative'],lost=t0['lost'],species=t0['lost_species'],caught=t0['hit'],caught_species=t0['hit_species'],
            risk_pass=bool(t0['lost_species']>=10 and min(t0['recall'],t0['recall_species'])>=.80))
        results[arm]=stats
        z,v=forecast['full']
        priority=set(rank[arm+'_full']['main']['rows'])
        for i,t in enumerate(table):
            t[arm+'_actual']=HUES[actual[i]] if actual[i]>=0 else 'other'
            t[arm+'_predicted']=HUES[z[i]] if z[i]>=0 else 'other'
            t[arm+'_lost']=bool(support[i] and actual[i]!=ref[i])
            t[arm+'_shortlist']=i in priority
            t[arm+'_M']=float(gap(y[i:i+1])[0])
            t[arm+'_pred_M']=float(gap(v[i:i+1])[0])
    decomposition=[]
    for complete in ['half','boost']:
        last='last'+complete.capitalize()
        pre='pre'+complete.capitalize()
        aa,y=actuals[complete];al,vl=actuals[last];ap,vp=actuals[pre]
        for group,mask in masks.items():
            cohort=mask&support
            decomposition.append(dict(scale=complete,group=group,n=count(mask),all_rms=rm(center(y-b),mask),
                end_rms=rm(center(vl-b),mask),prefix_rms=rm(center(vp-b),mask),interaction=rm(center(y-vl-vp+b),mask),
                M_interaction=rm(gap(y)-gap(vl)-gap(vp)+gap(b),mask),all_loss=count(cohort&(aa!=ref)),
                end_loss=count(cohort&(al!=ref)),pre_loss=count(cohort&(ap!=ref)),
                missing=count(cohort&(aa!=ref)&(al==ref)),rescued=count(cohort&(aa==ref)&(al!=ref)),
                diff=count(cohort&(aa!=al))))
    src.write_csv(D/'paths.csv',decomposition)
    old=precedent(q,pred)
    return dict(doses=results,score=all(results[k]['score_pass'] for k in ['down','up']),
       risk=all(results[k]['risk_pass'] for k in ['down','up']),old=old,seal=seal),table,rows
