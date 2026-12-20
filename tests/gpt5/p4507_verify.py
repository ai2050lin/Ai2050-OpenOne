"""Local only. Check identities, rerun reductions, independently reduce selected outputs."""
from p4507_base import *
import p4507_probe as probe,p4507_predict as forecast,p4507_identity as identity,p4507_fixture as fixture
from p4496_verify import eq,color,score0
def stage(m):
    print(parent.now(),m.ROOT.name,flush=True)
    plan,q,s=m.design()
    d=m.D
    need(read(m.ROOT/'plan.json')==plan,'plan')
    pf=read(m.ROOT/'preflight.json')
    b.host.reviewed(plan,m.ROOT,pf['preflight_id'])
    need(read(d/'selection.json')==s,'selection')
    ix=read(d/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(d) and ix['run_id'] is None,'inventory')
    if (d/'runtime.json').exists():
        r=read(d/'runtime.json')
        need(r['runtime']==b.runtime_identity() and r['plan']==file_sha(m.ROOT/'plan.json') and
             r['receipt']==file_sha(m.ROOT/'preflight.json'),'machine')
    rep,rows,summary=m.score(q,s,False)
    need(rep==read(d/'conclusion.json') and rows==lines(d),'summary')
    for name,table in [('cases.csv',rows),('pairs.csv',summary)]:
        need((d/name).is_file(),'table');src.write_csv(d/name,table)
    size=sum(p.stat().st_size for p in m.ROOT.rglob('*') if p.is_file())
    need(size<=(s['field_budget_mib']+s['budget_mib'])*2**20,'budget')
    return dict(start=ix['start'],end=ix['end'],state=ix['state'],index=file_sha(d/'index.json'),plan=digest(plan),bytes=size)
def split(x,j):
    a=x[j*680:j*680+680]
    b0=a.reshape(85,2,2,2,*a.shape[1:])
    return [('single',a),('double',b0[:,0,0]+b0[:,1,1]-b0[:,0,1]-b0[:,1,0])]
def independent():
    z=read(probe.D/'conclusion.json');n=0
    data=np.load(probe.D/'scores.npz');p=np.load(probe.D/'swap.npz')
    for mode in ['native','tail32']:
        y=data[mode][:,:,:11].astype(float);w=y.argmax(-1)
        eleven=y-y.mean(-1,keepdims=True);ten0=color(y)
        white=np.sqrt(10/11)*(y[...,9:10]-np.delete(y,9,axis=2).mean(-1,keepdims=True))
        eq((eleven**2).sum(-1),(ten0**2).sum(-1)+(white**2).sum(-1))
        for i,ctx in enumerate(['original','peerE']):
            a=16*i;b0=a+1
            t0=w[:,a]!=w[:,b0]
            for k,arm in enumerate(['unit','wrong','rolled','rest','whole','rollwhole']):
                c=a+4+2*k
                eq(sum(t0&(w[:,c]==w[:,b0])&(w[:,c+1]==w[:,a])),z['top'][ctx][mode][arm]['both']);n+=1
            for key,x in [('eleven',eleven),('ten',ten0),('white',white)]:
                for j,f in enumerate(FRAMES):
                    for tag,v in split(x,j):
                        t=v[...,b0,:]-v[...,a,:]
                        for d,name in enumerate(['copy','restore']):
                            r=z['tests']['_'.join([mode,key,ctx,name,f,tag])]
                            for ix,label in [(4,'unit_wrong'),(10,'rest_whole'),(12,'whole_rollwhole')]:
                                pred=(v[...,a+ix+d,:]-v[...,a+d,:])*(1-2*d)
                                eq(score0(t,pred),r[label]['R'][0]);n+=1
            for v in [np.load(probe.D/'unit.npy') if mode=='native' else p['fp']]:
                post=p['after' if mode=='native' else 'fp_after']
                eq(v[:,a],post[:,a+5]);eq(v[:,b0],post[:,a+4]);n+=2
    return n
def others():
    pred=dict(np.load(forecast.D/'oof.npz'));raw=np.load(probe.D/'scores.npz')['native']
    report=read(forecast.D/'conclusion.json');n=0
    target=color(raw[:,1])-color(raw[:,0])
    for k,p in pred.items():
        y=p[:,-10:].astype(float)
        eq(p,-p[np.arange(N)^2])
        for j,f in enumerate(FRAMES):
            for (tag,t),(_,u) in zip(split(target,j),split(color(p[:,-11:]),j)):
                eq(score0(t,u),report['ten_'+f+'_'+tag][k]['R'][0]);n+=1
    r=read(identity.D/'conclusion.json');tab=lines(identity.D)
    for label,items in r.items():
        rows=[x for x in tab if x['case'].startswith(label+'_')]
        need(len(rows)==340,'identity')
        for k,z in items.items():
            m=np.array([v[k] for v in rows]).reshape(85,4)
            eq(sum(m.min(1)>1e-9),z['strict']);eq((m>1e-9).sum()+(abs(m)<=1e-9).sum()/2,z['individual']);n+=2
    return n
@threadpool_limits.wrap(limits=3)
def main():
    print(parent.now(),'verify',flush=True);budget07(BASE);prior07()
    with fixture.t.inference_mode():fixture.test();fixture.readtest();fixture.regression()
    z={m.ROOT.name:stage(m) for m in [probe,forecast,identity]}
    need(all(z['probe']['end']<=z[k]['start'] for k in ['predict','identity']),'dependency')
    result=dict(script=file_sha(HERE/'p4507_verify.py'),prior=REF07,stages=z,checks=dict(intervention=independent(),other=others()),
                bytes=sum(v['bytes'] for v in z.values()))
    f=BASE/'audit.json'
    if not f.exists():save(f,result)
    need(read(f)==result,'drift')
    print(parent.now(),result['checks'],result['bytes'],file_sha(f),flush=True)
if __name__=='__main__':main()
