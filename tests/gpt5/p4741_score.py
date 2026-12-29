"""P4741 locked metrics and exploratory audits."""
from p4741_panel import *
from tools.power_analysis import check_phase
import json
def sq(a):return np.sum(a*a,-1)
def norm2(a):return (a*a).sum()
def skill(a,b):return 1-norm2(a-b)/norm2(a)
def top(x):return np.argmax(x,-1)
def est(d):
    u=d.reshape(320,4).mean(1)
    rng=np.random.default_rng(4741)
    draws=(u[::2][rng.integers(160,size=(10000,160))].mean(1)+u[1::2][rng.integers(160,size=(10000,160))].mean(1))*.5
    lo,hi=np.quantile(draws,[.025/12,1-.025/12])
    return dict(estimate=u.mean(),lo=lo,hi=hi,passed=bool(lo>0),pairs=int((u>0).sum()))
def rank(X):return np.argsort(-X,axis=-1,kind='stable')
def thresholds(L,D,S,h):
    n=len(D);i=np.arange(n);W=top(D);order=rank(D)
    steps=np.array([1,2,4,8]);out=[]
    for sign in [-1,1]:
        y=np.stack([L['plus' if sign>0 else 'minus'] if a==1 else L[str(a*sign)]for a in steps],1)
        change=top(y)!=W[:,None]
        first=change.argmax(1)
        depth=np.where(change.any(1),first+1,5)
        label=np.where(depth==5,-1,top(y)[i,first])
        out.append((depth,label,top(y)))
    def predict(x,s):
        ret=[]
        w=top(x)
        for si,sign in enumerate([-1,1]):
            gap=x[i,w,None]-x; gain=sign*h*(s-s[i,w,None])
            cost=np.divide(gap,gain,out=np.full_like(gap,np.inf),where=gain>1.e-12)
            pred=top(x[:,None]+s[:,None]*(sign*h*steps[:,None]))
            cross=pred!=w[:,None]
            j=cross.argmax(1);dep=np.where(cross.any(1),j+1,5)
            label=np.where(dep==5,-1,pred[i,j])
            ret.append((dep,label,pred,np.minimum(10.,cost.min(1))))
        return ret
    def compare(P,mask):
        def combine(O,j):return np.stack([x[j]for x in O],1)[mask]
        a,b,c=[combine(out,j) for j in range(3)]
        v,l,p=[combine(P,j) for j in range(3)]
        u=W[mask,None]
        same=(u==P[0][4][mask,None])
        flip=a<5;alarm=v<5
        good=(a==v)&same&(l==b)&flip
        third=b==order[mask,2,None]
        count=lambda x:int(x.sum())
        return dict(n=a.size,events=count(flip),objects=len(np.unique((i[mask][flip.any(1)]//2))),strict=count(good),detected=count(alarm&flip),
            bins=count((a==v)&flip),false=count(alarm&~flip),third=count(third),thirdHit=count(third&good),outside=count(flip&(b!=order[mask,1,None])),
            per_step=[dict(changes=count(y!=u),hit=count((y!=u)&same&(z==y)),false=count((y==u)&(z!=P[0][4][mask,None])))for y,z in zip(c.transpose(2,0,1),p.transpose(2,0,1))],
            mae=float(abs(a-v).mean()),mse=float(((a-v)**2).mean()),never=float(((5-a)**2).mean()))
    return out,lambda x,s:[(*k,top(x))for k in predict(x,s)],compare
def analyze(tag,fd):
    d=R/tag
    for k,b in read(d/'done.json').items():assert sha(d/k)==b,k
    assert sha(d/'early.npz')==read(d/'early.json')['sha']
    assert (d/'early.json').stat().st_mtime_ns < (d/'map.npz').stat().st_mtime_ns < (d/'scores.npz').stat().st_mtime_ns
    doc=read(R/f'{tag}.json');rows=doc['rows']
    e=np.load(d/'early.npz');m=np.load(d/'map.npz');t=np.load(d/'suffix.npz')
    labels=read(d/'arms.json');full=np.load(d/'scores.npz')
    raw=full['logits'].astype(float)
    assert np.isfinite(raw).all() and np.isfinite(full['kl']).all()
    assert (m['pos']==np.array([len(r['ids'])-1 for r in doc['cal']+rows])).all()
    n=len(rows);f=np.array([r['frame']for r in rows]);i=np.arange(n);swap=i^2;rev=i^1
    assert n==1280 and (f[rev]==(f^1)).all() and (f[swap]==f).all()
    def frame(x):return np.stack([x[f==j].mean(0)for j in range(4)])[f]
    def res(x):return x-frame(x)
    L=dict(zip(labels,center(raw[:,128:])))
    h=float(m['half']);z=m['z'].astype(float)[:,128:];dz=z[2]-z[1]
    D=L['D'];J=L['J'];cap=float(e['cap'])
    L['plus']=L['D+'];L['minus']=L['D-']
    def sl(k):return (L[k+'+']-L[k+'-'])/(2*h)
    def dif(x):return center(x[...,1,:,:]-x[...,2,:,:])/(2*h)
    lev=dif(t['levels'].astype(float))
    S=sl('D');T=S[rev]-S;T0=res(T)
    U=sl('shared')-S
    dx={key:dif(t[key].astype(float)) for key in t.files if key!='levels'}
    V=dx['kv'][1,0]-dx['kv'][0,0]
    audit=read(d/'audit.json')
    audit['S']=float(np.abs(lev[-1,0,0]-S).max())
    audit['product_cpu']=float(abs(m['gu'].astype(float).prod(-1)-m['z']).max())
    audit['otherS']=float(abs(sl('other')-S[rev]).max())
    assert max(audit.values())<.01,audit
    O=dict(audit=audit,h=h,unit=int(m['idx'][int(m['j'])]),cap=cap)
    def metrics(x,y=T):
        a=res(x);b=res(y)
        return dict(total=skill(y,x),within=skill(b,a),same=(a*b).sum()/norm2(b),power=norm2(a)/norm2(b),
            by_family=[skill(b[f//2==k],a[f//2==k])for k in [0,1]])
    variants={key:sl(key)-S for key in ['shared','back','rand','m0','m8','m14','restm0','restm8','restm14']}
    variants.update(swapKV=V,swapX=V[swap],swapBoth=U[swap])
    O['effects']={k:metrics(x)for k,x in variants.items()}
    O['complement']={}
    for key in ['m0','m8','m14']:
        a=variants[key];b=variants['rest'+key]
        O['complement'][key]=dict(added=metrics(a+b),residual=norm2(res(U-a-b))/norm2(res(U)),
            state_norm=float(np.linalg.norm(m[key],axis=1).mean()),joint_norm=float(np.linalg.norm(m['mD'],axis=1).mean()))
    O['cascade']=[]
    for j,r in enumerate(lev):
        O['cascade'].append(dict(free=metrics(r[1,0]-r[0,0]),fixed=metrics(r[1,1]-r[0,1])))
    O['branch']={}
    for k in ['att','mlp','rms','both']:
        x=dx[k][1,0]-dx[k][0,0];y=dx[k][1,1]-dx[k][0,1]
        O['branch'][k]=dict(toTarget=metrics(x),toFull=metrics(x,U),fixed=metrics(y,U))
    # Hadamard contrasts on a true 2x2 square. No regression or response labels.
    def quad(a,b):
        x=(a+b-b[swap]-a[swap])*.25
        c=(a-b+b[swap]-a[swap])*.25
        both=(a-b-b[swap]+a[swap])*.25
        parts=np.array([norm2(v)for v in [x,c,both]])
        assert np.allclose(x+c,(a-a[swap])/2)
        return dict(share=(parts/parts.sum()).tolist(),native=sq(a-a[swap]).mean().item(),
            xProj=float((x*(x+c)).sum()/norm2(x+c)),cacheProj=float((c*(x+c)).sum()/norm2(x+c)))
    O['quad']=dict(format=quad(U,V),slope=quad(S,dx['kv'][0,0]),start=quad(D,center(t['kv'][0,0,0].astype(float))))
    O['power']=check_phase(.23,320,1,.05/12)
    O['main']=dict(write=est(sq(T0-res(variants['m0']))-sq(T0-res(U))),
        receiver=est(sq(T0-res(V[swap]))-sq(T0-res(V))))
    def get(k):
        p=e['p'+k]
        return p[:,:11],p[:,11:22],np.clip(p[:,22],-cap,cap)
    O['early']={}
    for k in ['0','8','14']:
        x,s,w=get(k)
        O['early'][k]=dict(format=metrics(s[rev]-s),D=metrics(x,D),S=metrics(s,S),dz=metrics(w[:,None],dz[:,None]),
                              J=metrics(x+s*w[:,None],J),Dwin=int((top(x)==top(D)).sum()),Jwin=int((top(x+s*w[:,None])==top(J)).sum()))
    x,s,w=get('14');O['main']['early']=est(sq(T0)-sq(T0-res(s[rev]-s)))
    events,predict,compare=thresholds(L,D,S,h)
    low=np.diff(np.sort(D)[:,-2:],axis=-1).ravel()<=.5
    O['dose']={};preds={}
    for name,(a,b)in dict(hs0=get('0')[:2],hs8=get('8')[:2],hs14=(x,s),trueD=(D,s),trueS=(x,S),linear=(D,S)).items():
        v=predict(a,b);preds[name]=v
        O['dose'][name]={key:compare(v,mask)for key,mask in dict(all=i>=0,low=low,first=f<2,second=f>=2).items()}
    O['main']['dose']=est(np.mean([(5-y[0])**2-(v[0]-y[0])**2 for v,y in zip(preds['hs14'],events)],axis=0))
    assert abs(O['main']['dose']['estimate']-(O['dose']['hs14']['all']['never']-O['dose']['hs14']['all']['mse']))<1e-9
    gold=np.array([r['gold']for r in rows]);toks=np.array(doc['cols'])[:,0]
    nat=top(L['nat']);start=top(D);stop=top(J);changed=stop!=start
    def winner(a,b):
        c=top(a);d1=top(b);ok=(start==c)&(d1==stop)
        return dict(events=int(changed.sum()),names=int(len(set(i[changed]//2))),correct=int((ok&changed).sum()),
            false=int(((c!=d1)&~changed).sum()),third=int((stop==rank(D)[:,2]).sum()),typical=int((d1==gold).sum()))
    O['winner']={k:winner(a,b)for k,(a,b)in dict(predicted=(x,x+s*w[:,None]),trueD=(D,D+s*w[:,None]),knownZ=(D,D+s*dz[:,None]),
            actual=(D,L['pred']),truth=(D,J),linear=(D,D+S*dz[:,None])).items()}
    O['behavior']=dict(typical=int((gold==nat).sum()),free=int((full['tokens'][0,128:,0]==toks[gold]).sum()),both=int((nat==gold).reshape(-1,2).all(1).sum()),
        disagree=int((gold[::4]!=gold[2::4]).sum()),low=int(low.sum()),start=int((start==gold).sum()))
    O['support']={}
    for k,ix in dict(sameColor=gold==gold[swap],diffColor=gold!=gold[swap],known=(nat==gold)&(nat[rev]==gold),unknown=(nat!=gold)|(nat[rev]!=gold)).items():
        O['support'][k]=dict(n=int(ix.sum()),**{key:skill(T0[ix],res(v)[ix])for key,v in [('full',U),('kv',V),('x',V[swap]),('early',s[rev]-s)]})
    for j,r in enumerate(rows):
        def c(q):return vocab[int(q)]
        y=dict(model=tag,index=j,**r,partner=int(swap[j]),goldWord=c(gold[j]),free=int(full['tokens'][0,j+128,0]),winners={k:c(top(v[j])) for k,v in L.items()},
            response=T[j].tolist(),operation=U[j].tolist(),kv=V[j].tolist(),state=V[swap[j]].tolist(),forecast=(s[rev[j]]-s[j]).tolist(),dz=dz[j],pred_z=w[j],
            actual=[(int(k[0][j]),int(k[1][j])) for k in events],prediction=[(int(k[0][j]),int(k[1][j]))for k in preds['hs14']])
        fd.write(json.dumps(y,ensure_ascii=False)+'\n')
    return O
if __name__=='__main__':
    check_write(R,1<<30)
    for k,v in read(R/'seal.json').items():assert sha(ROOT/k)==v,k
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in MODELS:
            result=analyze(tag,file)
            write(R/f'{tag}_metrics.json',result)
            print(tag,{k:v['passed']for k,v in result['main'].items()})
