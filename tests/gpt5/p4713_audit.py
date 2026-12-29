"""Independent numerical checks, prompt controls and fixed diagnostics."""
from p4713_score import *
def audit(tag):
    f=R/tag[0]
    z=read(R/(tag+'_summary.json'))
    assert sha(R/'secondary.md').lower()=='36c68d10dcfed67f4279ec763f77d8692c9332d77b63c974a980300aed84ef0e'
    plan=read(f/'plan.json')
    assert max(read(f/'audit.json').values())<.005
    assert (R/'secondary.md').stat().st_mtime_ns<(f/'forecast.json').stat().st_mtime_ns
    log=(f/'progress.log').read_text('utf8')
    assert log.index('forecasts sealed')<log.index('paths B14')<log.index('complete')
    assert len(read(f/'audit.json'))==4
    d=read(R/(tag+'.json'))
    assert d==panel(tag,read(R/'groups.json'))
    assert len(set(x['text'] for x in d['rows']))==M
    x=dict(np.load(f/'results.npz'));p=dict(np.load(f/'forecast.npz'))
    assert all(np.isfinite(a).all()for a in [*x.values(),*p.values()])
    assert x['native'].shape==(M,11) and x['trace'].shape==(E,12,6,3)
    tests={}
    def check(name,a,b,tol=1e-5):
        tests[name]=float(np.max(np.abs(np.asarray(a)-np.asarray(b))/(1+np.abs(b))))
        assert tests[name]<tol,(tag,name,tests[name])
    oldf=prev/tag[0];ox=dict(np.load(oldf/'test.npz'));aa=dict(np.load(oldf/'arms.npz'))
    oldidx=[i for i in range(1280)if i%16 in [4,5,6,7]]
    base=ox['K'][oldidx].astype(float).reshape(320,-1)
    check('basis',base,p['X'])
    olda=cen(aa['midH'].astype(float)-aa['midV'].astype(float)).reshape(40,2,8,11)[:,:,:4].reshape(-1,11)
    dy=2*(olda-cen(ox['route'][oldidx].astype(float)))
    B=base@base.T
    mat=B+np.eye(320)*.05*B.trace()/320
    check('secant',mat@p['endpoint']@mat,dy@dy.T)
    src=np.load(oldf/'test_source.npz')
    pp=src['p'][oldidx].astype(float)
    prod=(pp*(1-pp)*src['gap'][oldidx]*ox['S'][oldidx]).reshape(320,-1)
    check('local',mat@p['local']@mat,prod@prod.T)
    for k in ['0','8','14']:
        b,h,s,r=p['gram'+k].astype(float)
        kernel=(b+h+s+r+r*s)/5
        g=kernel[:,:320]+.05*np.eye(320)
        sol=np.linalg.solve(g,np.column_stack([np.ones(320),kernel[:,320:]]))
        wt=sol[:,1:]+sol[:,0:1]*((1-sol[:,1:].sum(0))/sol[:,0].sum())
        check('predict'+k,wt.T@base[:,::17],p['d'+k].reshape(E*4,-1)[:,::17],.0003)
    def paths(key):return cen(x[key+'H'].astype(float)-x[key+'V'].astype(float))
    anchor=paths('orig')
    check('replay',x['origB'],x['native'][::4],.005)
    adj=paths('swap')-anchor
    aa1,bb1=np.triu_indices(11,1)
    def edges(a):return a[:,aa1]-a[:,bb1]
    den=np.square(edges(paths('mid')-anchor)).sum()
    for k in donor+['noise','blind','swap']:
        check('rescue_'+k,1-np.square(edges(paths(k)-anchor)).sum()/den,z['rescue'][k]['R'][0])
    for k in pieces:
        check('source_'+k,1-np.square(edges(paths(k)-paths('swap'))).sum()/np.square(edges(adj)).sum(),z['source'][k]['A']['R'][0])
    # Explicit row contrasts, no reliance on array reshape for eligibility coding.
    prefs=x['single'].reshape(G13,3,2,11).argmax(-1)
    outp=(R/(tag+'_cases.jsonl')).open('w',encoding='utf8')
    logs=[[],[]];nm=[[],[]];net=[[],[]]
    for i,r in enumerate(d['rows']):
        g=r['g'];y=x['native'][i].astype(float);u,v,w=prefs[g,:,0]
        rec=dict(model=tag,row=i,text=r['text'],ids=r['ids'],reference=prefs[g].tolist(),scores=y.tolist(),
                 first=colors[y.argmax()],arm=None,source=f'{tag[0]}/results.npz',cell=[g,*[r[k]for k in ('pos','letter','outside','active','focus')]])
        if not r['active'] and not r['focus']:
            j=i//4;t0=r['outside'];act=x['native'][i+2].astype(float)
            assert d['rows'][i+2]['active']==1
            rec.update(arm=j,name=x['name'][j].tolist(),control=[2*j,2*j+1],
                       targetMargin=float(y[u]-y[w]),otherMargin=float(act[u]-act[w]))
            n=x['name'][j].argmax()
            nm[t0].append(int(n==0)-int(n==2))
            if u!=w:
                logs[t0].append(y[u]-y[w]-act[u]+act[w])
                net[t0].append(int(y.argmax()==u)-int(y.argmax()==w))
        outp.write(json.dumps(rec,ensure_ascii=False)+'\n')
    outp.close()
    for j,cond in enumerate(['in','out']):
        for a,name in [(logs,'delta'),(nm,'nameNet'),(net,'net')]:
            check(cond+name,np.mean(a[j]),z['behavior'][cond][name][0])
    def factorial(data):
        h=data.reshape(G13,2,2,2,-1).astype(float)
        a=np.array([1,-1])[None,None,:,None,None]
        b=np.array([1,-1])[None,None,None,:,None]
        total=np.mean(h*h,axis=(1,2,3,4))
        cols=np.stack([np.mean(np.mean(h*k,(2,3))**2,axis=(1,2))for k in [1,a,b,a*b]])
        check('orthogonal'+str(h.shape[-1])+str(len(tests)),cols.sum(0),total,1e-8)
        return dict(energy=[ci(q,total)for q in cols],average=[ci(q/total)for q in cols])
    res={k:factorial(v)for k,v in dict(K=x['D'][:E],A=adj,native=cen(x['native'][2::4].astype(float)-x['native'][::4])).items()}
    res['joint']=dict(visible=x['native'][::4].argmax(-1).tolist(),correct=[])
    # Same metric with true test contrasts. Never a forecast.
    def distance(y):
        q0=y[:E];y=y.reshape(4,G13,8,12,-1)
        sel=np.arange(G13)^8
        others=np.stack([y[0,sel],y[1],y[2],y[3,sel],y[0,:,np.arange(8)^2].transpose(1,0,2,3),
                         y[0,:,np.arange(8)^1].transpose(1,0,2,3),y[3,sel]]).reshape(7,*q0.shape)
        others[:6]*=np.linalg.norm(q0,axis=-1,keepdims=True)/np.linalg.norm(others[:6],axis=-1,keepdims=True)
        v=np.concatenate([q0[None],others-q0],0).reshape(8,E,-1)
        s=v@base.T
        return np.stack([sq(v)]+[np.einsum('ijk,ijk->ij',s@p[k],s)for k in ['local','endpoint']])
    for k in ['0','8','14']:
        check('distance'+k,distance(p['d'+k].astype(float)),p['energy'+k],.0005)
    raw=distance(x['D'].astype(float));real=np.array(z['actual']);diag={}
    for j,metric in enumerate(scales):
        rr=block(raw[j].T)
        pred=1-rr[:,1:]/rr[:,:1]
        err=np.abs(pred-real)
        diag[metric]=dict(mae=ci(err[:,:6].mean(1)),joint=ci(err[:,3]),R=ci(pred[:,3]))
    res['oracle']=diag
    v=x['native'][::4].argmax(-1).reshape(G13,2,2,2)
    res['winnerChange']=dict(rename=ci((v[:,:,0]!=v[:,:,1]).mean((1,2))),relation=ci((v[:,:,:,0]!=v[:,:,:,1]).mean((1,2))))
    res.pop('joint')
    write(R/(tag+'_diagnostic.json'),res)
    write(R/(tag+'_audit.json'),dict(checks=tests,runtime=read(f/'audit.json'),plan=plan))
    print(tag,len(tests),max(tests.values()),[round(u[0],3) for u in res['K']['energy']],{k:round(d['mae'][0],3)for k,d in diag.items()})
if __name__=='__main__':
    old.verify(R/'seal.json')
    for tag in sys.argv[1:]or MODELS:audit(tag)
