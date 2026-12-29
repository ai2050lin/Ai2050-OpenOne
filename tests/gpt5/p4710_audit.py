"""Recalculate signed prediction, condition coefficients and 55 pairwise contrasts from raw outputs."""
from p4710_causal import *
def audit(tag):
    f=R/tag[0]
    assert read(f/'plan.json')['seal']==sha(R/'seal.json')
    for record in ['initial','condition','done']:
        for k,h in read(f/(record+'.json')).items():assert sha(f/k)==h,k
    order=[p.stat().st_mtime_ns for p in (R/'seal.json',f/'initial.json',f/'raw.npz',f/'condition.json',f/'arms.npz',f/'done.json')]
    assert all(i<j for i,j in zip(order,order[1:]))
    doc,y,cal,pred,cond,arms=load(tag)
    assert doc==make(tag,read(R/'groups.json'))
    assert len({r['text'] for k in ['train','rows','oldverb','oldlex','oldname'] for r in doc[k]})==1392
    assert max(read(f/'audit.json').values())<.005
    assert len(arms)==(35 if tag=='glm' else 16)
    assert cal.shape==(36,3,2,11)
    assert all(z.shape==(576,11) and np.isfinite(z).all() for z in arms.values())
    assert np.isfinite(y).all() and np.isfinite(cal).all()
    errors=[]
    def check(a,b):
        v=float(np.abs(a-b).max())
        errors.append(v)
        assert v<1.e-7,v
    u,v=np.triu_indices(11,1)
    def err(x):
        return ((x[...,u]-x[...,v])**2).mean()
    def solve(gram,labels):
        n=len(labels);g=gram[:,:n];test=gram[:,n:]-g.mean(1,keepdims=True)
        g=g-g.mean(1,keepdims=True)
        w=np.linalg.solve(g-g.mean(0)+np.eye(n)/20,labels-labels.mean(0))
        return labels.mean(0)+(test-test.mean(0)).T@w
    train=training(tag)
    c=(train[1::2]+train[::2])/2;d=train[::2]-c
    for k in (0,8,14):
        data=np.load(f/f'kernels{k}.npz')
        g=data['diff']*np.outer(data['m'][:192],data['m'])
        G=(7*data['end']+3*data['tail']+10*g)/20
        check(G,data['D'])
        cp=solve(data['C'],c)
        dp=np.linalg.solve(G[:,:192].T+np.eye(192)/20,G[:,192:]).T@d
        check(cp+dp,pred['pair'+str(k)][::2])
        check(cp-dp,pred['pair'+str(k)][1::2])
        check(solve(data['plain'],train),pred['plain'+str(k)])
    shapes0=read(f/'shapes.json')
    oldy=center(np.load(prev09/tag[0]/'anchors.npz')['y'])
    for k,chosen in enumerate(shapes0):
        ix=np.arange(384)//2%4==k if k<4 else np.ones(384,bool)
        x=oldy[:,ix];nd=x[-1]-x[0]
        actual=(x-x[0]).reshape(9,-1)
        B=curve(anchor)
        losses=np.sum(B**2,axis=1)*(nd**2).sum()-2*B@(actual@nd.reshape(-1))
        check(np.array(grid[np.argmin(losses)]),np.array(chosen))
    j=np.arange(576)
    observed=np.stack([arms[str(i)]for i in range(len(doses))])
    stats=read(R/f'{tag}_metrics.json')
    for key,info in [('blind',pred['pair14'][:576]),('natural',y[:576])]:
        model=cond['type']if key=='natural'else pred['blind_type']
        for i,(a,b)in enumerate(doses):
            # Independent normalization via logistic difference.
            w,c0,slope=np.array(shapes0)[2*(j%16>=8).astype(int)+(j//2)%2].T
            sig=lambda val:1/(1+np.exp(-2*slope*(val-c0)))
            g=((sig(w*a+(1-w)*b)-sig(0))/(sig(1)-sig(0)))[:,None]
            check(info*(1-g)+g*info[j^1],model[i])
        for name,ii in [('positive',[0,1,2,3,4,5,8,9,10,11]),('negative',[6,7]),('middle',[3,4,5,8,9,10,11]),('corner',[0,1,2])]:
            q=stats['dose'][key][name]['type']
            check(1-err(model[ii]-observed[ii])/err(info-observed[ii]),q['R'][0])
            a=observed[ii].argmax(-1);b=model[ii].argmax(-1)
            assert (a==b).sum()==q['hit']
            f1=a!=y[:576].argmax(1);f2=b!=info.argmax(1)
            assert (f1&f2).sum()==q['flip']['tp']and (~f1&f2).sum()==q['flip']['fp']
    cp,dp=split(pred['pair14'][:576]);ca,da=split(y[:576])
    for key,v1,v2,avg in [('C',cp,ca,train.mean(0)),('D',dp,da,0),('joint',pred['pair14'][:576],y[:576],train.mean(0))]:
        check(1-err(v1-v2)/err(v2-avg),stats['init']['main']['pair14'][key][0])
    r=read(R/f'{tag}_causal.json')
    pref=np.asarray(r['pref'])
    pair=arms['0'].astype(float)-arms['1'].astype(float)
    for h in range(4):
        i=np.arange(0,576,16)+h*4
        i=i[pref[i]!=pref[i+1]]
        z=(pair[i]-pair[i+1])/2
        a=np.arange(len(i));check((z[a,pref[i]]-z[a,pref[i+1]]).mean(),r['adv']['cells'][h][0][0])
    assert len((R/f'{tag}_cases.jsonl').read_text('utf8').splitlines())==576
    print(tag,'checked',len(errors),max(errors),'GPU',max(read(R/tag[0]/'audit.json').values()))
if __name__=='__main__':
    old.verify(R/'seal.json')
    if (R/'final.json').exists():old.verify(R/'final.json')
    for tag in sys.argv[1:]or MODELS:audit(tag)
