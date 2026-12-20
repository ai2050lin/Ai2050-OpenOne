"""P4487 local-only replay, auxiliary algebra and raw decision readback."""
from p4487_common import *
import p4473_verify as audit
import p4487_field as field, p4487_forecast as forecast,p4487_native as native,p4487_coverage as coverage
def replay(mod):
    stage=audit.stage(mod)
    _,q,s=mod.design()
    need(read(mod.D/'selection.json')==s,'selection')
    rep,tab,sums=mod.score(q,s,False)
    need(read(mod.D/'conclusion.json')==rep and lines(mod.D)==tab,'score')
    src.write_csv(mod.D/'cases.csv',tab)
    if sums:src.write_csv(mod.D/'pairs.csv',sums)
    return stage
def near(a,b):
    need(abs(a-b)<1e-9,f'numeric {a} versus {b}')
@threadpool_limits.wrap(limits=3)
def verify(modules):
    disk(BASE);parent_check()
    q=getgrid();rows=both(q)[DEV:]
    stages={m.ROOT.name:replay(m) for m in modules}
    need(stages['field']['end']<stages['native']['start'],'lease')
    raw=np.load(native.D/'scores.npy');pred=audit.decisions(raw,q)
    need(len(rows)==len(pred)==2*HOLD,'size')
    for i,r in enumerate(lines(native.D)):
        need(r['case']==rows[i]['case_id'] and [r[k] for k in native.ARMS]==list(pred[i]),'first tokens')
    f0=read(forecast.D/'conclusion.json');f=np.load(forecast.D/'locked.npz')
    rep=read(native.D/'conclusion.json');calib=read(coverage.D/'conclusion.json')
    for j,k in enumerate(['card','profile']):
        a=f[k+'_true']
        for name,cmp in f0[k]['results']['coef']['against'].items():
            near(1-((a-f[k+'_'+name])**2).sum()/(a*a).sum(),cmp['simple'][0])
        x=raw[j*HOLD:(j+1)*HOLD,:,:11].astype(float)
        z=(x[0::8]+x[6::8]-x[2::8]-x[4::8],x[1::8]+x[7::8]-x[3::8]-x[5::8])
        z=np.stack(z);z-=z.mean(-1,keepdims=True)
        denom=(z[:,:,0]**2).sum()
        for arm,r in rep[k]['loss'].items():
            t=native.idx(arm)
            near(1-(z[:,:,0]*z[:,:,t]).sum()/denom,r[0])
            if arm.startswith('retain_'):
                near(((z[:,:,t]-z[:,:,native.idx('all')])*z[:,:,0]).sum()/denom,rep[k]['recovery'][arm[7:]][0])
    old=np.load(eff.D/'scores.npy')[DEV:DEV+HOLD]
    y=audit.decisions(old,q);y=y[:,0]!=y[:,eff.idx('full')]
    table=lines(coverage.D)
    for limit,obj in calib.items():
        for k,v in obj['arms'].items():
            w=np.array([r[k+limit] for r in table])
            near(w.sum(),int(limit));near(w[y].sum(),v['missed'])
    out=dict(stages=stages,bytes=sum(r['bytes'] for r in stages.values()),source=REF,
         ids=len(rows),arms=len(native.ARMS),decisions=pred.size,scope='local same-node replay',
         script=file_sha(HERE/'p4487_verify.py'))
    return out
if __name__=='__main__':
    out=verify([field,forecast,native,coverage])
    path=BASE/'audit.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'audit')
    print(out['bytes'],out['decisions'],file_sha(path))
