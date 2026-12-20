"""Score changes of native colour preference and 9998 under part interchange."""
from p4458_exchange import (np,D,read,prev,cap,ARMS,PANELS,calibrated,need,f64,margin,color,rms,TRAIN,INDICES)

def contrast(x,center=False):
    d=(x[::2]-x[1::2]).reshape(-1,2)
    if center:d=d-d.mean(0)
    return d.ravel()

def share(a,b):
    return float(a@(a-b)/(a@a)) if a@a>0 else None

def strength(s,i,j):
    # rows [outer,inner] with originally different strict first colours i,j
    a=s[::2]
    b=s[1::2]
    p=np.arange(len(i))
    return (a[p,i]-a[p,j])+(b[p,j]-b[p,i])

def interval(d,other,mask,boot):
    num=boot@((d*(d-other)*mask).reshape(-1,2).sum(1))
    den=boot@((d*d*mask).reshape(-1,2).sum(1))
    ix=den>0
    return np.quantile(num[ix]/den[ix],[.025,.975]).tolist() if ix.any() else None

def score(q,sel):
    need(q==read(D/'questions.json'),'input')
    with np.load(prev.D/'weights.npz') as f:coef=f['a33']
    dose=[]
    pool={k:[] for k in ARMS if k!='sham'}
    actions=list(pool)
    for label,source,n in PANELS:
        with np.load(source/'natural_b33.npz') as f:bits=f['product'][0]
        with np.load(D/(label+'_dose.npz')) as f:
            columns={k:f['column_'+k] for k in ['top16','ctrl0','ctrl1']}
            result=calibrated(bits,columns,sel)
            for k,v in result.items():need(np.array_equal(v,f[k]),'dose reconstruction')
        dose.append(result)
        for k in actions:
            path=source/'base.npz' if k=='base' else D/(label+'_'+k+'.npz')
            with np.load(path) as f:
                trial={name:f[name] for name in ['scores','raw','up','gate','product']}
                need(f['states'].shape==(6,n,5120),'states')
            if k=='base':est=np.zeros(n)
            else:
                ix=sel[k] if k!='all' else slice(None)
                z=f64(bits[:,ix])
                y=f64(result[k]) if k.startswith('ctrl') else z[np.arange(n)^1]
                est=(y-z)@coef[ix]
            trial['projected_up_change']=est
            pool[k].append(trial)
    ratios=np.stack([np.concatenate([r[k+'_ratio'] for r in dose]) for k in ['ctrl0','ctrl1']])
    gains=np.stack([np.concatenate([r[k+'_gain'] for r in dose]) for k in ['ctrl0','ctrl1']])
    ids=sum(q['design']['choices'],[])
    cols=q['design']['colors']
    table=[]
    for i,r in enumerate(q['cases']):
        table.append({k:r[k] for k in ['case_id','noun','role','phrase','order','form']})
        for j in range(2):
            table[i]['ctrl'+str(j)+'_ratio']=float(ratios[j,i])
            table[i]['ctrl'+str(j)+'_gain']=float(gains[j,i])
    hue,sc,u,z,m,pred={},{},{},{},{},{}
    for k,parts in pool.items():
        data={key:np.concatenate([r[key] for r in parts]) for key in parts[0]}
        need(np.array_equal(cap.to_bits(cap.as_float(data['up'])*cap.as_float(data['gate'])),data['product']),'product')
        v=data['raw'].astype(float)
        s=data['scores']
        need(v.shape==(1600,48) and s.shape==(1600,16) and np.isfinite(s).all() and np.isfinite(v).all(),'complete')
        groups=[]
        for j,group in enumerate(q['design']['choices']):
            sub=v[:,[ids.index(g) for g in group]]
            need(max(abs(np.logaddexp.reduce(sub,1)-s[:,j]))<1e-5,'scores')
            groups.append(sub.max(1))
        need(np.all(s[:,13]>=s[:,14]) and np.all(s[:,13]>=v.max(1)),'max')
        for i,token in enumerate(s[:,11]):
            if token in ids:need(v[i,ids.index(token)]==s[i,13],'token')
        hue[k]=color(s,q)
        sc[k]=np.stack(groups,1)
        u[k]=f64(data['up'])
        z[k]=f64(data['product'])
        m[k]=margin(v,q)
        pred[k]=data['projected_up_change']
        for i,r in enumerate(table):
            j=hue[k][i]
            r[k+'_answer']=cols[j] if j>=0 else 'tie' if s[i,13]==s[i,14] else 'noncolour'
            for name,y in [('u',u),('z',z),('M',m),('predicted_du',pred)]:r[k+'_'+name]=y[k][i]
    boot=np.random.default_rng(4458).multinomial(80,[1/80]*80,2000)
    passed=bool(np.min(ratios)>=.98 and np.max(ratios)<=1.02)
    report=dict(calibrated=passed,dose=[float(ratios.min()),float(ratios.max())],gain=[float(gains.min()),float(gains.max())],frames={})
    pairs=[]
    for label,ix in dict(old0=TRAIN[0],old1=TRAIN[1],**INDICES).items():
        ref=hue['base'][ix]
        a,c=ref[::2],ref[1::2]
        valid=(a>=0)&(c>=0)
        different=valid&(a!=c)
        same=valid&(a==c)
        num=[int(different[j::2].sum()) for j in (0,1)]
        gap={k:strength(sc[k][ix],a,c) for k in actions}
        d=gap['base']
        need(np.all(d[different]>0),'strict score')
        entry=dict(eligible=num,distinct=int(different.sum()),same=int(same.sum()),arms={})
        for k in actions:
            new=hue[k][ix]
            lost=(new!=ref)&(ref>=0)
            won=(new==ref[np.arange(320)^1])&np.repeat(different,2)
            block=dict(s=share(d[different],gap[k][different]),ci=interval(d,gap[k],different,boot),
                    by_order=[share(d[j::2][different[j::2]],gap[k][j::2][different[j::2]]) for j in (0,1)],
                    strict=int((ref>=0).sum()),lost=int(lost.sum()),donor=int(won.sum()),
                    joint=int(won.reshape(-1,2).all(1).sum()),same_lost=int((lost&np.repeat(same,2)).sum()),
                    different_lost=int((lost&np.repeat(different,2)).sum()),
                    M_rms=rms(m[k][ix]-m['base'][ix]),up_rms=rms(u[k][ix]-u['base'][ix]),
                    up_prediction_error=rms(u[k][ix]-u['base'][ix]-pred[k][ix]))
            for name,y in [('u',u),('z',z),('M',m)]:
                for center in [True,False]:
                    block[name+('_center' if center else '_raw')]=share(contrast(y['base'][ix],center),contrast(y[k][ix],center))
            entry['arms'][k]=block
        for i in np.flatnonzero(different):
            pairs.append(dict(group=label,first=table[ix[2*i]]['case_id'],second=table[ix[2*i+1]]['case_id'],
                 noun=table[ix[2*i]]['noun'],order=table[ix[2*i]]['order'],**{k:gap[k][i] for k in actions}))
        ctrl=max(abs(entry['arms'][k]['s']) for k in ['ctrl0','ctrl1'])
        effect=entry['arms']['top16']['s']
        entry.update(power=min(num)>=10,passed=bool(passed and min(num)>=10 and effect>=.1 and effect>ctrl+.05))
        report['frames'][label]=entry
    report['passed']=all(report['frames'][name]['passed'] for name in ['old0','old1','A','B'])
    return report,table,pairs
