"""Recompute response changes, full transfer, stability and later compensation separately."""
from p4464_cross import (r,u,np,ARMS,CLAMP,D,read,need,NINE,rms,HUES,f64,color)
from p4462_run import maxima,center,gap

def score(q,sel):
    index=np.array(sel['indices'])
    rows=[q['cases'][j] for j in index]
    gold=np.array([x['gold'] for x in rows])
    group=np.array(sel['groups'])
    order=np.array([x['order'] for x in rows])
    organ=np.array([x['field'] for x in rows])
    other=np.arange(len(rows))^1
    with np.load(D/'native.npz') as f:
        z=f64(f['z'])
        delta=f64(f['control'])-z[:,NINE.index(15391)]
        scale=float(f['scale'])
        act=f64(f['up'])[:,-1];gate=f64(f['gate'])[:,-1]
    dz=z[other,-1]-z[:,-1]
    discrepancy=delta/scale-dz
    table=[]
    for i,x in enumerate(rows):
        item={k:x[k] for k in ['symbol','family','name','noun','field','order','form']}
        table.append(dict(**item,case_id=sel['groups'][i]+'_'+x['case_id'],row=int(index[i]),source=int(index[i^1]),
            group=sel['groups'][i],donor=rows[i^1]['noun'],ref=HUES[gold[i]],z=float(z[i,-1]),change=float(dz[i]),
            matched_discrepancy=float(discrepancy[i]),up=float(act[i]),gate=float(gate[i])))
    values={}
    for key in ARMS+CLAMP:
        with np.load(D/(key+'.npz')) as f:y=maxima(f['raw'].astype(float),q)[0];s=f['scores']
        top=color(s,q);v=center(y);m=gap(y)
        need(np.isfinite(m).all() and len(top)==len(group),'values')
        values[key]=(m,v,top)
        for i,t in enumerate(table):
            t[key+'_M']=float(m[i])
            t[key+'_winner']=HUES[top[i]] if top[i]>=0 else 'other'
            t[key+'_token']=int(s[i,11])
    base,bv,bt=values['base']
    need(np.array_equal(bt,gold),'stable base')
    contrast=values['all'][0]-values['residual'][0]-values['mlp'][0]+base
    for v,i in zip(table,contrast,strict=True):v['interaction']=float(i)
    report=dict(n=len(rows),unique=len(set(index)),species=len(set(x['symbol'] for x in rows)),
        facts=len(set((x['symbol'],x['field']) for x in rows)),families=len(set(x['family'] for x in rows)),primary={})
    summary=[]
    for panel in ['alias','species']:
        for ord0 in ['NP','PN','pooled']:
            for desc,extra in [('all',np.ones(len(rows),bool)),('white',gold==9),('flower',organ=='flower'),('fruitseed',organ=='fruitseed')]:
                selx=(group==panel)&extra
                if ord0!='pooled':selx&=order==ord0
                need(selx.any(),'strata')
                def norm(x):return rms(x[selx])
                denM=norm(base[other]-base)
                denV=norm(bv[other]-bv)
                ok=bool(denM>=.25 and denV>=.25)
                diff=norm(discrepancy)/max(1e-12,norm(dz))
                def losses(k):return int((values[k][2][selx]!=bt[selx]).sum())
                def amp(k):return norm(values[k][0]-base)
                def ratios(k):
                    m,v,_=values[k]
                    return (norm(m-base[other])/denM if denM>=.25 else None,norm(v-bv[other])/denV if denV>=.25 else None)
                def passes(k):return bool(ok and max(ratios(k))<=.25)
                def transfer(k):return bool(passes('all') and passes(k))
                def compensation(k):return bool(amp(k)>=1.25*amp('unit') and losses(k)>losses('unit'))
                mod=bool(diff<=.02 and amp('unit')>=max(.25,2*amp('matched')))
                for k in ARMS+CLAMP:
                    m,v,top=values[k]
                    em,ev=ratios(k)
                    summary.append(dict(panel=panel,order=ord0,subset=desc,arm=k,n=int(selx.sum()),
                        raw_change=amp(k),vector_change=norm(v-bv),lost=losses(k),
                        lost_distinct=len(set(index[selx&(top!=bt)])),M0=denM,V0=denV,
                        M_error=norm(m-base[other]),V_error=norm(v-bv[other]),M_ratio=em,V_ratio=ev,
                        M_interaction=norm(contrast),norm_error=diff,positive=passes('all'),
                        transfer=transfer(k),protected=transfer(k) and losses(k)==0,compensation=compensation(k) if k in CLAMP else ''))
                if ord0!='pooled' and desc=='all':
                    report['primary'][panel+'_'+ord0]=dict(n=int(selx.sum()),positive=passes('all'),modulation=mod,
                        transfer=[k for k in ARMS if transfer(k)],protected=[k for k in ARMS if transfer(k) and losses(k)==0],
                        compensation=[k for k in CLAMP if compensation(k)],unit_change=amp('unit'),
                        matched=amp('matched'),error=diff,interaction=norm(contrast),unit_lost=losses('unit'),
                        all_lost=losses('all'))
    return report,table,summary
