"""Decomposition with a common reference level, disjoint calibration, and a fixed-winner retrospective ledger."""
from p4462_run import (np,read,file_sha,rms,src,save,host,cap,D,WHITE,need,v,r,n,a,c,FRAME,f64,margin,TRAIN,parent,time,
    source,tail,center,maxima,forecast,cohorts,endpoint,gap,rival,check_write)

def rival_terms(y,i,j):
    # Always define centred terms with equal weights per colour, not per token spelling.
    dev=center(y)
    mid=rival((y[i]+y[j])/2)
    win=rival(y)
    w=dev[i,WHITE]-dev[j,WHITE]
    f=dev[j,mid]-dev[i,mid]
    s=(dev[j,win[j]]-dev[j,mid])-(dev[i,win[i]]-dev[i,mid])
    d=gap(y)[i]-gap(y)[j]
    need(np.allclose(d,w+f+s,rtol=0,atol=1e-10),'rival identity')
    ambiguous=np.sum(np.delete(y,WHITE,axis=1)==y[np.arange(len(y)),win,None],axis=1)>1
    return dict(white=w,fixed_rival=f,switch=s,other=f+s,uncentred_white=y[i,WHITE]-y[j,WHITE],
         uncentred_rival=y[j,win[j]]-y[i,win[i]],difference=d),mid,win,ambiguous

def layer_ledger(q,x,y,cols):
    z=rival(y)
    final={}
    raw={}
    diagnostic={}
    state=x['state']
    raw[34]=state@x['head'].T
    scales={34:r.inv(state)}
    for layer,h in tail():
        raw[layer]=h@x['head'].T
        scales[layer]=r.inv(h)
    ref=scales[40]
    token=np.arange(len(y))
    w=cols[:,WHITE]
    other=cols[token,z]
    prev=np.zeros(len(y))
    for l,logits in raw.items():
        score=(logits[token,w]-logits[token,other])*ref[:,0]
        final['through33' if l==34 else 'B'+str(l-1)]=score-prev
        prev=score
        diagnostic['hs'+str(l)]=maxima(logits*scales[l],q)[0]
    final['numeric']=gap(y)-prev
    need(np.allclose(sum(final.values()),gap(y),atol=1e-9),'sum')
    need(rms(final['numeric'])<.2,'late discrepancy')
    return final,diagnostic

def metrics(pred,true,i,j):
    obs=(true[i]-true[j]).reshape(-1,2)
    dif=(pred[i]-pred[j]).reshape(-1,2)
    er=dif-obs
    null=rms(obs)
    return dict(rmse=rms(er),null=null,ratio=rms(er)/null if null>0 else None,max_abs=float(abs(er).max()),
       NP=rms(er[:,0]),PN=rms(er[:,1]),ties=int((obs==0).sum()),sign=int((obs*dif>0).sum()),
       nonties=int((obs!=0).sum())),np.sum(er**2,1),np.sum(obs**2,1)

def ci(weights,loss,total):
    den=weights@total
    good=den>0
    if not good.any():return [None,None]
    return np.quantile(np.sqrt((weights@loss)[good]/den[good]),[.025,.975]).tolist()

def part_stats(summary,d,terms):
    ss=d@d
    for name,v0 in terms.items():
        summary[name+'_rms']=rms(v0)
        summary[name+'_share']=float(v0@d/ss) if ss>0 else None

def compute(q,rows,first):
    start=time.monotonic()
    def log(step):
        now=time.monotonic()-start
        line=f'{parent.now()} scoring {step}/8 elapsed_s={now:.1f} ETA_s={now*(8-step)/max(step,1):.1f}'
        print(line,flush=True)
        if first:
            with (D/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
        need(now<900 and min(parent.ram())>2*2**30,'resources')
        check_write(D,2**28)
    log(0)
    x=source(q)
    y,cols=maxima(x['raw'],q)
    need(np.array_equal(gap(y),margin(x['raw'],q)),'M')
    log(1)
    pred,per=forecast(q,x)
    with np.load(n.D/'predictions.npz') as f:
        for k in ['nine','full','one']:
            need(np.allclose(pred[k],f['34_final_'+k][:1792,1],atol=1e-6),'prior '+k)
    log(2)
    sets=cohorts(q,rows,x)
    final,diag=layer_ledger(q,x,y,cols)
    log(3)
    y0=gap(y)
    v0=rival(y)
    pouts=dict(**pred,**{k:gap(x) for k,x in diag.items()})
    arrays=dict(values=y,cols=cols,**pred,**{'eleven_'+k:v for k,v in per.items()},**final,**diag)
    if first:np.savez(D/'data.npz',**arrays)
    with np.load(D/'data.npz') as f:
        need(set(arrays)==set(f.files) and all(np.array_equal(f[k],vv) for k,vv in arrays.items()),'prediction')
    summary=[]
    perf=[]
    details=[]
    checks=[]
    ledger_rows=[]
    colors=q['design']['colors']
    counts=np.random.default_rng(4462).multinomial(80,[1/80]*80,2000)
    cases=[]
    for ctr,(frame,ix) in enumerate(FRAME.items()):
        ep=endpoint(frame)
        for idx in ix:
            row=rows[idx]
            item={k:row[k] for k in ['case_id','noun','order','role']}
            item.update(frame=frame,W=float(y[idx,WHITE]),C=float(y[idx,v0[idx]]),rival=colors[v0[idx]],
                 white_top=bool(x['labels'][idx]==WHITE),M=float(y0[idx]),pred_rival=colors[rival(per['combined'][idx:idx+1])[0]])
            item.update({k:float(a1[idx]) for k,a1 in pouts.items()})
            item.update({'ledger_'+k:float(a1[idx]) for k,a1 in final.items()})
            cases.append(item)
        for tag,pairs in sets[frame].items():
            need(len(pairs)>0 and np.all(pairs[:,0]%2==pairs[:,1]%2),'role')
            ii,jj=pairs.T
            i,j=ep[ii].ravel(),ep[jj].ravel()
            terms,mid,win,amb=rival_terms(y,i,j)
            d=terms['difference']
            info=dict(frame=frame,cohort=tag,pairs=len(pairs),names=len(np.unique(pairs//2)),
                 endpoints=len(np.unique(pairs)),stable=int(np.sum((x['labels'][ep[pairs]]==WHITE).all(axis=(1,2)))))
            ss={**info,'n':len(i),'unique':int((~amb[i]&~amb[j]).sum()),
              'different_rival':int(((win[i]!=win[j])&~amb[i]&~amb[j]).sum()),
              'nonzero_switch':int((abs(terms['switch'])>1e-8).sum()),
              'correlation':float(np.corrcoef(terms['white'],terms['other'])[0,1])}
            part_stats(ss,d,terms)
            summary.append(ss)
            ledger=dict(**info)
            part_stats(ledger,d,{k:val[i]-val[j] for k,val in final.items()})
            ledger_rows.append(ledger)
            weights=counts[:,ii//2].astype(float)*counts[:,jj//2]
            out={}
            for method,guess in pouts.items():
                values,loss,total=metrics(guess,y0,i,j)
                lo,hi=ci(weights,loss,total) if method in ['combined','nine'] else [None,None]
                vv=per.get(method,diag.get(method))
                hits=None
                if vv is not None:
                    ix0=ep[np.unique(pairs)].ravel()
                    top=rival(vv)
                    unique=ix0[~amb[ix0]]
                    hits=int((top[unique]==win[unique]).sum())
                out[method]=values
                perf.append(dict(**info,method=method,**values,lo=lo,hi=hi,correct_rival=hits,
                      unique_rows=len(unique) if vv is not None else None))
            ratio=out['combined']['ratio']
            checks.append(dict(**info,combined=ratio,old=out['nine']['ratio'],
                        passed=bool(len(pairs)>=20 and info['names']>=12 and ratio is not None and ratio<=.75 and
                          (tag not in ('fixed','stable') or ratio<=.9*out['nine']['ratio']))))
            if tag in ('fixed','stable'):
                for l,(aa,bb) in enumerate(zip(i,j)):
                    details.append(dict(frame=frame,cohort=tag,first=rows[aa]['case_id'],second=rows[bb]['case_id'],
                      first_name=rows[aa]['noun'],second_name=rows[bb]['noun'],role=rows[aa]['role'],order=rows[aa]['order'],
                      first_rival=colors[win[aa]],second_rival=colors[win[bb]],tie=bool(amb[aa] or amb[bb]),
                      common=colors[mid[l]],**{k:float(val[l]) for k,val in terms.items()},
                      **{k:float(val[aa]-val[bb]) for k,val in final.items()},
                      combined=float(pred['combined'][aa]-pred['combined'][bb]),
                      prior=float(pred['nine'][aa]-pred['nine'][bb])))
        log(ctr+4)
    src.write_csv(D/'decomposition.csv',summary)
    src.write_csv(D/'prediction.csv',perf)
    src.write_csv(D/'ledger.csv',ledger_rows)
    src.write_csv(D/'criteria.csv',checks)
    if first:save(D/'groups.json',{k:{tag:p.tolist() for tag,p in z.items()} for k,z in sets.items()})
    need(read(D/'groups.json')=={k:{tag:p.tolist() for tag,p in z.items()} for k,z in sets.items()},'groups')
    main=[v for v in checks if v['frame']!='S' and v['cohort'] in ('fixed','stable','kept','retained')]
    need(len(main)==16,'primary')
    host.write(D,dict(passed=all(w['passed'] for w in main),tests=main,late_error=rms(final['numeric'])),
               cases,details,first)
