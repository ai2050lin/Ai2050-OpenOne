"""Unseal only after CUDA acquisition. F contrasts are changes in the original ordered colour gap."""
from p4460_path import (D,CPU,r,a,t,m,g,read,src,np,f64,rms,cap,margin,color,FRAME,PANELS,ARMS,OLD,
   NINE,need,load_data)
import p4460_score as pred

def estimate(d,u,b,groups):
    total=d@d
    effect=.5*(u+d-b)
    rows=np.stack([d*d,(u-d)**2,b*b,d*effect],1)
    sample=groups@rows
    sample=sample[sample[:,0]>0]
    out=sample[:,1:]/sample[:,:1]
    out[:,:2]=np.sqrt(out[:,:2])
    return dict(only=rms(d-u)/rms(d),rescue=rms(b)/rms(d),share=float(d@effect/total),
        interaction=rms(d-u-b)/rms(d),ci=np.quantile(out,[.025,.975],axis=0).T.tolist())

def score(q,sel):
    need(read(D/'questions.json')==q and read(D/'selection.json')==sel,'frozen')
    with np.load(CPU/'predictions.npz') as f:data={k:f[k] for k in f.files}
    with np.load(CPU/'weights.npz') as f:w={'coeff':f['coeff']}
    obs=pred.observed()
    x,y=m.base(q)
    ids=sum(q['design']['choices'],[])
    details=[{k:t[k] for k in ('noun','role','form','order','case_id')} for t in q['cases']]
    raw,z,M,G,P,F,Y={},{},{},{},{},{},{}
    baseline=margin(x,q)
    for k in ARMS:
        trial=[load_data(p,k) for p in PANELS]
        if k in OLD:
            z[k]=obs['product'] if k=='full' else data['product']
        else:
            for part,(name,path,n) in zip(trial,PANELS):
                need(np.array_equal(cap.to_bits(cap.as_float(part['up'])*cap.as_float(part['gate'])),part['product']),'product')
                if k in ('up','gate'):
                    begin=sum(p[-1] for p in PANELS[:[p[0] for p in PANELS].index(name)])
                    for key in ('gate','up'):
                        need(np.array_equal(f64(part[key]),(obs if key==k else data)[key][begin:begin+n]),'hybrid')
                else:
                    with np.load(D/(name+'_field_'+k+'.npz')) as f:
                        for j in ['up','gate','product']:need(np.array_equal(f[j][0][:,NINE],part[j]),'trace')
            z[k]=f64(np.concatenate([v['product'] for v in trial]))
        raw[k]=np.concatenate([v['raw'] for v in trial]).astype(float)
        s=np.concatenate([v['scores'] for v in trial])
        need(all(v['states'].shape==(6,p[-1],5120) for v,p in zip(trial,PANELS)),'states')
        need(np.isfinite(s).all() and np.all(s[:,13]>=raw[k].max(1)),'output')
        for j,group in enumerate(q['design']['choices']):
            need(max(abs(np.logaddexp.reduce(raw[k][:,[ids.index(i) for i in group]],1)-s[:,j]))<1e-5,'raw')
        Y[k]=color(s,q)
        M[k]=margin(raw[k],q)
        G[k]=m.gaps(raw[k],q,y)
        P[k]=data['dz_'+('zero' if k=='base' else k)]
        F[k]=pred.zraw(x,data,w,P[k])
        predicted=margin(F[k],q)-baseline
        for i,v in enumerate(details):
            h=Y[k][i]
            v[k+'_M']=float(M[k][i])
            v[k+'_pred_shift']=float(predicted[i])
            v[k+'_answer']=q['design']['colors'][h] if h>=0 else 'tie' if s[i,13]==s[i,14] else 'noncolour'
    need(np.array_equal(x,raw['base']) and np.array_equal(y,Y['base']),'replay')
    valid=m.valid_pairs(y)
    rng=np.random.default_rng(4460)
    rows=[]
    arms=[]
    units=[]
    summary={}
    for key,ix in FRAME.items():
        ii=ix[::2]//2
        j=ii[valid[ii]]
        base=G['base'][j]
        d={k:G[k][j]-base for k in ARMS}
        full=d['full']
        names,groups=np.unique([details[jj*2]['noun'] for jj in j],return_inverse=True)
        n=len(names)
        counts=rng.multinomial(n,[1/n]*n,2000)[:,groups]
        # One multiplicity per name for every occurrence of that name.
        report=dict(names=n,eligible=len(j),total=rms(full),
            projection=estimate(full,d['up'],d['gate'],counts),
            sparse=estimate(full,d['top'],d['rest'],counts))
        report['control_only']=rms(full-d['size'])/rms(full)
        checks={}
        for k in ARMS[1:]:
            ztrue=z[k]-z['base']
            result=pred.measure(q,x,y,ix,raw[k],F[k],ztrue,P[k])
            result.update(changed=int(((y[ix]>=0)&(Y[k][ix]!=y[ix])).sum()),strict=int((y[ix]>=0).sum()),
               actual_vs_full=rms(full-d[k])/rms(full))
            checks[k]=result
            arms.append(dict(frame=key,arm=k,**{j:v for j,v in result.items() if j!='each'}))
        for jj in j:
            rows.append(dict(frame=key,noun=details[jj*2]['noun'],order=details[jj*2]['order'],index=int(jj),
                first=details[jj*2]['case_id'],second=details[jj*2+1]['case_id'],**{k:G[k][jj] for k in ARMS}))
        for j0,unit in enumerate(NINE):
            dz=(z['full']-z['base'])[ix,j0]
            u=(z['up']-z['base'])[ix,j0]
            gg=(z['gate']-z['base'])[ix,j0]
            units.append(dict(frame=key,unit=unit,magnitude=rms(dz),interaction=rms(dz-u-gg),
               up_projection=float(dz@(.5*(u+dz-gg))/(dz@dz)) if dz@dz>0 else None))
        report['methods']=checks
        ok=min(checks['full']['each'])>=10 and rms(full)>=.25
        for k in ['projection','sparse']:
            report[k]['passed']=bool(ok and max(report[k]['only'],report[k]['rescue'])<=.5)
        report['prediction']=bool(ok and checks['top']['D_error']<=.5*checks['top']['D_total'])
        summary[key]=report
    need(len(rows)==252,'pairs')
    src.write_csv(D/'arms.csv',arms)
    src.write_csv(D/'units.csv',units)
    return dict(frames=summary,**{k:all(v[k]['passed'] if k!='prediction' else v[k] for j,v in summary.items()
        if j!='S') for k in ['projection','sparse','prediction']}),details,rows
