from p4593_seal import *
N=30;WTS=weights9(np.arange(N))
PERM=np.random.default_rng(4593).choice([-1.,1.],(100000,N))
seen=(np.indices((6,6))<3).any(0)
swaps=[(list(range(6)),list(range(6))),([0,1,3,2,4,5],[0,1,5,4,3,2]),([0,1,2,3,5,4],[0,1,2,5,4,3])]
def start(stage):
    guard93();d=verified(stage);s=jsonread(D/'seal.json')
    need(jsonread(d/'index.json')['start']>s['time'],'time')
    check(D/'pred.npz',s['pred']);check(D/'panel.json',s['panel']);check(D/'formula.md',s['formula'])
    check(Path(__file__).with_name('p4593_seal.py'),s['code'])
    check(verified(s['cal'])/'index.json',s['index'])
    need(np.array_equal(np.load(d/'cases.npy'),np.array(jsonread(D/'panel.json')['cases'])[48:]),'source')
    return d,np.load(D/'pred.npz')
def loss(x):return np.mean((x*x).reshape(N,-1),1)
def gain93(e,ref):
    a=np.stack([WTS@v for v in ref.values()])
    diff=np.stack([v-e for v in ref.values()],1)
    p=(1+(np.abs(PERM@diff)>=abs(diff.sum(0))-1.e-11).sum(0))/100001
    return dict(vs=list(ref)[a[:,0].argmin()],ci=ci(1-(WTS@e)/a.min(0)),p=float(max(p)),wins=int((diff.min(1)>0).sum()))
def holm(tests):
    q=0.
    for i,v in enumerate(sorted(tests.values(),key=lambda z:z['p'])):
        q=max(q,min(1.,v['p']*(len(tests)-i)));v['holm']=q;v['pass']=bool(q<.05 and v['ci'][1]>0)
def linear(z,w):
    # Ignore every hidden value, including for centering.
    x=z[:,seen]-z[:,:1,0]
    return (x.transpose(0,2,1)@w).transpose(0,2,1).reshape(len(z),3,3,z.shape[-1])+z[:,:1,:1]
def candidates(z,p,i):
    u,v=swaps[i]
    t=z[:,u][:,:,v].copy();t[:,3:,3:]=np.nan
    arm=controls(t,3,t[:,0,0])
    forms=np.array([0,1,1,0,0,1]);r=forms[u[3:]];c=forms[v[3:]]
    arm['form']=t[:,3:,c]+t[:,r,3:]-t[:,r[:,None],c[None,:]]
    arm['copy']=t[:,r[:,None],c[None,:]]
    arm['low']=estimate(t,3,.1,2);arm['W']=linear(t,p['W'])
    arm['fitOrder']=linear(t,p['W2']if i==1 else p['W'])
    if i==2:arm['restore']=linear(z,p['W'])[:,[0,2,1]][:,:,[2,1,0]]
    need(all(a.shape==(len(z),3,3,11) and np.isfinite(a).all()for a in arm.values()),'models')
    return arm
def table(d,p):
    raw=np.load(d/'scores.npz');y=cent(raw['y'].astype(float).reshape(360,6,6,11))
    base=raw['full'][np.load(d/'cases.npy')[:,0]].argmax(1)[:,None,None]
    tests={};models={};extra={}
    for i,(u,v) in enumerate(swaps):
        ref=y[:,u][:,:,v][:,3:,3:];b0=ref.argmax(-1);cand=candidates(y,p,i)
        obj={};err={}
        for k,t in cand.items():
            f=t-ref;c=t.argmax(-1)
            err[k]=dict(total=loss(f),inter=loss(dc(f)))
            obj[k]=dict(correct=int((c==b0).sum()),changed=int((base!=b0).sum()),hit=int(((base!=b0)&(c==b0)).sum()),bad=int(((base==b0)&(c!=b0)).sum()),total=float((f*f).mean()),inter=float((dc(f)**2).mean()))
        models[str(i)]=obj
        for tag,func in [('total',lambda x:x),('inter',dc)]:
            for comp,choices in [('simple',['add','zero','form','col','copy']),('low',['low']),('fitOrder',['fitOrder']),('restore',['restore'])]:
                if comp not in err and comp!='simple':continue
                if comp=='fitOrder'and i!=1:continue
                k=f'{i}_{tag}_{comp}'
                row=gain93(err['W'][tag],{l:err[l][tag] for l in choices})
                (tests if (i==0 or(i==1 and comp=='low'))else extra)[k]=row
            if i==0:
                for lab,lst in [('frame',[0,1]),('form',[0,1]),('object',[0,1,2])]:
                    ids=np.indices((30,2,3,2))[dict(frame=1,form=3,object=2)[lab]].ravel()
                    for x in lst:
                        se=ids==x
                        extra[f'{tag}_{lab}_{x}']=gain93(loss(func((cand['W']-ref)[se])),{'low':loss(func((cand['low']-ref)[se]))})
        if i==0:np.savez(D/'nine.npz',actual=ref,**cand)
    need(len(tests)==6,'prereg')
    holm(tests)
    save(D/'competition.json',dict(tests=tests,models=models,diagnostic=extra))
    print(tests,models['0'],flush=True)
if __name__=='__main__':
    table(*start(sys.argv[1]))
