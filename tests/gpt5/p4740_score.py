"""P4740. Frozen contrasts, separate conditional controls and per-name bootstrap."""
from p4740_panel import *
import json
def sq(x):return (x*x).sum(-1)
def err(a,b):return sq(a-b)
def gaps(a,b):
    return err(center(a),center(b))/5
def rank(x):return np.argsort(-x,axis=1,kind='stable')
def top(x):return x.argmax(-1)
def margin(x,k):
    i=np.arange(len(x))
    return x[i,k[:,0]]-x[i,k[:,1]]
def gains(a,b):
    u=(a-b).reshape(-1,8).mean(1)
    assert u.shape==(384,)
    q=np.random.default_rng(4740).integers(384,size=(10000,384))
    lo,hi=np.quantile(u[q].mean(1),[.025/12,1-.025/12])
    return dict(base=a.mean(),test=b.mean(),drop=u.mean(),relative=1-b.mean()/a.mean(),lo=lo,hi=hi,passed=bool(lo>0),win=int((u>0).sum()))
def loss(X,Y,P,Q,mask):
    x,y,p,q=[rank(m[mask])for m in (X,Y,P,Q)]
    a,b,c,d=[r[:,0]for r in (x,y,p,q)]
    flip=a!=b;alarm=c!=d;hit=(a==c)&(b==d)
    third=b==x[:,2];at=d==p[:,2]
    other=flip&(b!=x[:,1]);ao=alarm&(d!=p[:,1])
    cnt=lambda t:int(t.sum())
    def cases(t):return int(len(np.unique(np.flatnonzero(mask)[t]//8)))
    return dict(n=len(a),D55=gaps(X,P)[mask].mean(),J55=gaps(Y,Q)[mask].mean(),
        Dwin=cnt(a==c),Jwin=cnt(b==d),both=cnt(hit),Dtop2=cnt((x[:,:2]==p[:,:2]).all(1)),Dthird=cnt(x[:,2]==p[:,2]),
        Dmae=abs(margin(X[mask]-P[mask],x)).mean(),Jmae=abs(margin(Y[mask]-Q[mask],y)).mean(),
        flips=cnt(flip),names=cases(flip),called=cnt(alarm),correct=cnt(flip&hit),detected=cnt(flip&alarm),false=cnt(~flip&alarm),
        third=cnt(third),thirdNames=cases(third),thirdCalled=cnt(at),thirdCorrect=cnt(third&hit&at),thirdFalse=cnt(at&~third),
        outside=cnt(other),outsideCalled=cnt(ao),outsideCorrect=cnt(other&hit&ao),outsideFalse=cnt(ao&~other))
def split(x,f):
    # Balanced within each object parity group. Use only descriptive true means here.
    y=x.reshape(384,8,-1);o=y.mean(1,keepdims=True)
    fr=np.stack([x[f==k].mean(0)for k in range(16)])[f].reshape(y.shape)
    p=np.array([o[j::2].mean(0)for j in range(2)])[np.arange(384)%2]
    g=y.mean((0,1))
    den=sq(y-g).mean()
    return dict(total=den,parity=sq(p-g).mean()/den,frame=sq(fr-p).mean()/den,object=sq(o-p).mean()/den,interaction=sq(y-o-fr+p).mean()/den)
def analyze(tag,fd):
    d=R/tag;doc=read(R/(tag+'.json'));rows=doc['rows']
    for k,h in read(d/'done.json').items():assert sha(d/k)==h,k
    assert sha(d/'reference/scores.npz')==read(d/'reference.json')['scores']
    assert not {r['name'].casefold() for r in rows}&{r['name'].casefold()for r in doc['cal']}
    f=np.array([r['frame']for r in rows]);n=len(f);alt=np.arange(n)^1
    assert (f[alt]==(f^1)).all() and [r['group']for r in rows]==list(np.arange(n)//8)
    e=np.load(d/'rows_early.npz');m=np.load(d/'rows_map.npz')
    cal=np.load(d/'calibration.npz')['truth'];c=np.load(d/'cal_early.npz')
    scores=np.load(d/'scores.npz');arms=read(d/'rows_arms.json')
    L=dict(zip(arms,center(scores['logits'].astype(float))))
    h=float(m['half']);cap=float(e['cap'])
    D=L['D'];J=L['J'];S=(L['plus']-L['minus'])/(2*h);z=m['z'].astype(float);dz=z[2]-z[1]
    cr=center(np.load(d/'reference/scores.npz')['logits'].astype(float))
    calerr=abs(cr[3]-cal[:,14:25]).max()
    serr=abs((cr[4]-cr[5])/(2*h)-cal[:,3:14]).max()
    assert max(serr,calerr)<.01
    a,b=np.triu_indices(11,1);err0=D-e['p14'][:,14:25]
    np.testing.assert_allclose(((err0[:,a]-err0[:,b])**2).mean(1),gaps(D,e['p14'][:,14:25]),atol=1e-10)
    check=e['p14']+(cal-c['p14']).reshape(32,16,-1)[:16].mean(0)[f]
    np.testing.assert_allclose(check,e['14n16'])
    out=dict(unit=int(m['idx'][int(m['j'])]),step=h,cap=cap,check=[calerr,serr],audit=read(d/'audit.json'))
    masks={'all':np.ones(n,bool),'new':np.arange(n)>=2560,'screen':np.arange(n)<2560}
    gap=margin(D,rank(D));masks['low']=(gap>0)&(gap<=.5)
    gold=np.array([r['gold']for r in rows]);toks=np.array(doc['cols'])[:,0]
    out['behavior']={k:dict(n=int(i.sum()),typical=int((top(L['nat'])[i]==gold[i]).sum()),free=int((scores['tokens'][0,i,0]==toks[gold[i]]).sum()),color=int(np.isin(scores['tokens'][0,i,0],toks).sum()))for k,i in masks.items()}
    out['split']={k:split(x,f)for k,x in dict(D=D,J=J,S=S,dz=dz[:,None],change=J-D).items()}
    def get(key):
        u=e[key]
        return u[:,14:25],u[:,3:14],np.clip(u[:,2],-cap,cap)
    u,v,w=get('p14');r,s,t=get('14n16')
    p=u+v*w[:,None];q=r+s*t[:,None]
    effect={k:(L[k+'P']-L[k+'M'])/(2*h)for k in ('shared','back','rand')}
    out['main']={'D':gains(gaps(u,D),gaps(r,D)),'S':gains(err(v,S),err(s,S)),'J':gains(gaps(p,J),gaps(q,J)),
        'shift':gains(err(S,S[alt]),err(effect['shared'],S[alt]))}
    def fam(x):return np.stack([x[f==j].mean(0)for j in range(16)])[f]
    def res(x):return x-fam(x)
    def fit(x,y):
        return dict(total=err(x,y).mean(),common=err(fam(x),fam(y)).mean(),within=err(res(x),res(y)).mean(),
            skill=1-err(res(x),res(y)).sum()/sq(res(x)).sum())
    out['fit']={k:{name:fit(x,y) for name,x,y in [('D',D,a),('S',S,b),('dz',dz[:,None],c[:,None]),('J',J,a+b*c[:,None])]}for k in ['p0','p8','p14','14n16','mean16']for a,b,c in [get(k)]}
    out['grid']={};out['events']={};out['stress']={}
    for k in [a for a in e.files if a.startswith(('p','0','8','14','mean16'))]:
        x,y,l=get(k)
        out['grid'][k]=[gaps(x,D).mean(),err(y,S).mean(),err(l[:,None],dz[:,None]).mean(),gaps(x+y*l[:,None],J).mean(),int((top(x)==top(D)).sum()),int((top(x+y*l[:,None])==top(J)).sum())]
    modes=dict(zero=(u,v,w),few=(r,s,t),trueD=(D,s,t),knownS=(D,S,t),knownZ=(D,s,dz),linear=(D,S,dz),onlyD=(r,v,w),onlyS=(u,s,w),global16=get('14global'),mean16=get('mean16'),wrong=get('14wrong'))
    for name,sel in masks.items():
        out['events'][name]={k:loss(D,J,x,x+y*l[:,None],sel) for k,(x,y,l) in modes.items()}
        out['stress'][name]={k:{j:loss(D,L[k],x,x+y*l*h,sel)for j,(x,y,_) in modes.items()if j in ('zero','few','trueD','linear')}for k,l in dict(plus=1,minus=-1,largeP=2,largeM=-2).items()}
    out['format']={}
    for k,y in dict(stay=S,**effect).items():
        x=D if k=='stay' else L[k]
        out['format'][k]=dict(S=err(y,S[alt]).mean(),D=gaps(x,D[alt]).mean(),R_D=1-gaps(x,D[alt]).sum()/gaps(D,D[alt]).sum(),
             R_S=1-err(y,S[alt]).sum()/err(S,S[alt]).sum(),changed=loss(D,D[alt],D,x,masks['all']),
             by_side=[1-err(y,S[alt])[i::2].sum()/err(S,S[alt])[i::2].sum()for i in [0,1]])
    out['real']={k:dict(recovery=1-gaps(L[k],J).sum()/gaps(D,J).sum(),kl_nat=scores['kl'][arms.index(k)].mean().item(),events=loss(D,J,D,L[k],masks['all']))for k in ['zero','few','global','true','NR','nat']}
    tr=np.load(d/'rows_track.npz');out['trace']={}
    for key in tr.files:
        if key=='levels':continue
        a,b,c=tr[key].astype(float).sum(0)
        out['trace'][key]=dict(recovery=(2*c-a)/b,mean_norm2=a/n,true_norm2=b/n)
    ll=center(tr['levels'].astype(float));st=(ll[:,1]-ll[:,2])/(2*h)
    out['lens']=[dict(Smean=sq(x).mean(),Sdiff=sq(x-x[alt]).mean(),Serr=err(x,S).mean(),fit=fit(x,s))for x in st]
    for i,row in enumerate(rows):
        def trip(y):return [vocab[j]for j in rank(y[i:i+1])[0,:3]]
        z0=dict(model=tag,i=i,**row,colors=vocab[:11],full_top2=scores['tokens'][:,i].tolist(),nat=trip(L['nat']),D=trip(D),J=trip(J),gap=gap[i],dz=dz[i],S=S[i].tolist(),pred={k:[trip(x),trip(x+y*l[:,None]),l[i]]for k,(x,y,l)in modes.items()if k in ['zero','few','trueD']},actual_few=trip(L['few']),actual_shift=trip(L['shared']),arms=arms)
        fd.write(json.dumps(z0,ensure_ascii=False)+'\n')
    return out
if __name__=='__main__':
    check_write(R,1<<30)
    tags=sys.argv[1:]or list(MODELS)
    tmp='case_results' if len(tags)==3 else 'check_'+tags[0]
    with (R/(tmp+'.jsonl')).open('w',encoding='utf8')as fd:
        for tag in tags:
            o=analyze(tag,fd);write(R/(tag+'_metrics.json'),o);print(tag,o['main'],flush=True)
