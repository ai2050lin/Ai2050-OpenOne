"""Held-family test of signed native contributions and receiver-side selection."""
from p4491_base import *
ROOT=BASE/'joint';D=ROOT/'local';PF=ROOT/'preflight.json'
PRIMARY='signed'
CONTROL=['flat','energy','random','query','select']
def prior():prior91()
def design():
    return plan91(__file__,'joint','带符号单元写入和真实查询能否预测颜色效应、异名与最强竞争者',
       '只使用已锁定的原生乘积和实际读入比例，可预测单题颜色响应和同属花果差，并定位同物异名。',
       '原生乘积按实际投影列传至两头，对每个词片扣开发参照后，以查询对物名的权重加和。对照均值、单支、异位、强度、随机和完整 V。',
       'Exposed P4490 old tensors. For the 256 previously selected units, signed V vector via '
       'C=Wv diag(gamma) down, original per-token inverse RMS, clean attention vs fixed developer '
       'average mass and length distribution per part. Controls energy, random, query-only and selection-only. '
       'Full V term as reference only. Predict peer-free P4488 natural minus V-only hue response by ridge '
       '.25 on training-centered unit features per part, leave one family out among 85 genera, other old '
       'families only. Require R>.1 gain>=.05 lower>0 vs zero and all listed controls single AND interaction '
       'in both forms. Both parts concatenated solely for matching. Require >=.5 reciprocal across BOTH '
       'frames, gain>=.1 over P4490 raw V and flat lower>0. Strongest wrong name among 169: report exact '
       'match in both directions vs frozen raw-V competitor and response competitor, averaged over both frames. '
       'Require >=.10 and gain >=.05 lower>0 vs flat, energy, random. These are confusion diagnostics, '
       'not measured editing damage. Stable42, unshared30 and near20 descriptive. 4000 family resamples '
       'seed4475 fixed distractors and fits. 72 MiB CPU 900s.',
       dict(primary=PRIMARY,controls=CONTROL))
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=REF91))
def source_parts(q):
    # Component means by fraction of name span. Correctly align one prefix with both parts.
    keep,ix,si,pos=slots(q);n=al.parts(q)[1];dev=keep[keep<DEV]
    need(len(dev)==188,'calibration')
    den=upstream.binmap(q)
    bins=(n[:,None]-1)*10+np.arange(10)
    mask=np.arange(10)[None,:]<n[:,None]
    def slot_value(raw):
        u=inflate(raw,q)
        inv=den@raw[:int(n[dev].sum())]
        mu=inv[bins]*mask[:,:,None]
        return u-mu
    for j,(h0,values) in enumerate(rollpoint(q)):
        k,w,pi,V,temp,m,m0,Q=values
        a=w[:,0]*m[:,0,None];t=pi[:,0]*m0[:,0,None]
        inv=units.weights90(h0)[1]
        total=np.zeros((3,len(si),128))
        for l in units.LS:
            z=np.load(units.D/f'b{l}.npz');zz=f64(z['z']).reshape(len(si),3,units.K)
            links=z['links'][j].astype(float).reshape(3,units.K,128)
            total+=zz.transpose(1,0,2)@links
        d=[slot_value(v*inv) for v in total]
        raw=f64(np.load(span.D/f'b{h0}.npz')['raw'])
        need(np.max(abs(slot_value(raw)-(V-temp)))<5e-6,'V calibration')
        yield h0,a,t,values,d
def features(q):
    data={};full=[];swap=np.arange(TOTAL)^4
    def put(k,x):data.setdefault(k,[]).append(x)
    for h0,a,t,info,d in source_parts(q):
        k,w,pi,V,temp,m,m0,Q=info
        def mix(u,v):return np.einsum('ij,ijk->ik',u,v)
        for key,x in zip(['signed','energy','random'],d):put(key,mix(a,x))
        put('flat',mix(t,d[0]))
        put('mass_only',mix(pi[:,0]*m[:,0,None],d[0]))
        put('within_only',mix(w[:,0]*m0[:,0,None],d[0]))
        put('otherpart',mix(a[swap],d[0]))
        put('query',Q[:,0])
        put('select',mix(a,temp))
        put('full',mix(a,V-temp))
        put('full_flat',mix(t,V-temp))
        put('full_within',mix(w[:,0]*m0[:,0,None],V-temp))
        put('full_mass',mix(pi[:,0]*m[:,0,None],V-temp))
        put('full_other',mix(a[swap],V-temp))
    return {k:np.concatenate(v,1) for k,v in data.items()}
def confusion(M,T):
    g,p,ok=bothways(M);_,h0,mask=bothways(T)
    return (p==h0)&ok&mask
def predict(x,y,f):return anchor.forecast_y(x,y,f)
def evaluation(q,data,f,y,pred):
    sub=labelsets(q);report={};summary=[];table=[]
    full=matrix(data['full']);raw=rivals.inputs('V')
    truth=[(s:=pair.unit(datasets(y)[340*i:340*(i+1)]))[::2]@s[1::2].T for i in range(2)]
    matrices={k:matrix(x) for k,x in data.items()}
    matrices['Vraw']=raw
    def measure(S):
        hit=np.stack([bothways(m)[0] for m in S])
        return (hit>1e-12).all(0)
    matches={k:measure(S) for k,S in matrices.items()}
    need(matches['Vraw'].sum()==34,'replay')
    refs=dict(raw=raw,response=truth)
    comp={tag:{k:np.concatenate([confusion(m,v) for m,v in zip(S,t0)],1) for k,S in matrices.items()} for tag,t0 in refs.items()}
    for k,w in matches.items():
        rep=report[k]=dict(mutual=int(w.sum()),pairs=int(w.reshape(-1,2).all(1).sum()),
            bygroup={t:int(w[u].sum()) for t,u in sub.items()},
            competitors={t:aggregate(rr[k],f) for t,rr in comp.items()})
        if k=='Vraw':continue
        for i,name in enumerate(FRAMES):
            sl=slice(i*HOLD,(i+1)*HOLD)
            z=pred[k][sl];u=y[sl]
            stats0=stats(u,z,z*0,f);rep[name]=stats0
            summary.append(dict(method=k,frame=name,mutual=rep['mutual'],pairs=rep['pairs'],
                 r=stats0['record']['R'][0],interaction=stats0['interaction']['R'][0],
                 raw=rep['competitors']['raw'][0],response=rep['competitors']['response'][0]))
    u=report[PRIMARY];w=matches[PRIMARY].astype(float)
    u['identity_gain']={k:aggregate(w-matches[k],f) for k in ['flat','Vraw']}
    u['identity_pass']=u['mutual']>=85 and all(x[0]>=.10 and x[1]>0 for x in u['identity_gain'].values())
    u['rival_gain']={t:{k:aggregate(rr[PRIMARY].astype(float)-rr[k],f) for k in ['flat','energy','random']} for t,rr in comp.items()}
    u['rival_pass']=all(u['competitors'][t][0]>=.10 and all(x[0]>=.05 and x[1]>0 for x in c.values()) for t,c in u['rival_gain'].items())
    for i,name in enumerate(FRAMES):
        sl=slice(HOLD*i,HOLD*(i+1));v=u[name]
        ctl={k:stats(y[sl],pred[PRIMARY][sl],pred[k][sl],f) for k in CONTROL}
        u[name+'_vs']=ctl
        u[name+'_pass']=all(z['passed'] for a in [v,*ctl.values()] for z in a.values())
        rows=q['cases'][DEV+sl.start:DEV+sl.stop]
        for j,r in enumerate(rows):
            species=(j//8)*2+(j%4)//2
            def opponent(S):
                _,p0,_=bothways(S[i])
                other=p0[species,j%2]
                return rows[(other//2)*8+2*(other%2)+1-j%2]['noun']
            table.append(dict(frame=name,case=r['case_id'],noun=r['noun'],part=r['field'],taxon=r['taxon'],
              alias_status=int(matches[PRIMARY][species]),predicted_rival=opponent(matrices[PRIMARY]),
              raw_rival=opponent(raw),response_rival=opponent(truth),
              err=float(np.linalg.norm(y[i*HOLD+j]-pred[PRIMARY][i*HOLD+j]))))
    return report,table,summary
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('read',0,4)
    contract(q);data=features(q);log('assemble',1,4)
    y=observed();f=fam(q)
    pred={k:predict(x,y,f) for k,x in data.items()}
    log('predict',2,4)
    out=evaluation(q,data,f,y,pred);log('checks',3,4)
    items=dict(modes=np.array(list(data)),pred=np.stack(list(pred.values())),
          signed=data[PRIMARY],flat=data['flat'],full=data['full'],full_flat=data['full_flat'])
    if first:np.savez(D/'pred.npz',**items)
    with np.load(D/'pred.npz') as v:need(all(np.array_equal(v[k],x) for k,x in items.items()),'file')
    log('done',4,4)
    return out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
