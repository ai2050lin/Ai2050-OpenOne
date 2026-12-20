"""Predict donor contrasts on held families. No receiver features used."""
from p4511_effects import *
import re
MAP=BASE11/'map';MD=MAP/'local'
MAPRULE=dict(goal='After observing the two-sided effect, test a single linear rule for color response from B28 and B30 donor outputs alone. No test logits or receiver inputs. Conditional on two donor forwards.',
    input='On card rows of other families, fit mean response over four recipients given natural donor B minus A. One shared linear map across parts and name types. Fit y for native, apply to both output precisions. Transfer variant trained only on opposite name register. No offsets. Ridge .25 times mean squared training length. Also compare simple baselines and one and sixteen head coordinates chosen by training coefficient norm times training RMS.',
    thresholds='Primary ten centered shared and opposite models R>.10 and R gains>=.05 family lower>0 against spelling trigrams, token count difference, energy, shuffled species orientation separately. Require every frame, part, precision and held register. Secondary always report negatives. No selection on test labels. 4000 family resamples 4475. Also check receiver-dependent residual, raw head amplitude and numeric errors. Exposed post hoc.')
def data_map(q):
    # Axis order: frame, genus, part, donor register, feature.
    rows=testrows(q)
    h=[f64(np.load(probe.D/f'head{l}.npy')[:,0,:128]).astype(float) for l in (28,30)]
    def delta(x):
        a=x.reshape(2,85,2,2,2,-1)
        return (a[:,:,:,1]-a[:,:,:,0]).reshape(680,-1)
    gram=[]
    for v in rows:
        name='#'+v['noun'].lower()+'#'
        gram.append({name[j:j+3] for j in range(len(name)-2)})
    lut={v:j for j,v in enumerate(sorted(set.union(*gram)))}
    x=np.zeros((N,len(lut)))
    for j,gs in enumerate(gram):x[j,[lut[k] for k in gs]]=1/np.sqrt(len(gs))
    length=np.array([len(v['spans']['N']) for v in rows],float)
    return dict(pair=delta(np.column_stack(h)),B28=delta(h[0]),B30=delta(h[1]),spelling=delta(x),
      length=delta(length),energy=delta(np.column_stack([np.linalg.norm(v,axis=1) for v in h])))
def outputs():
    u=np.load(D11/'units.npz')
    data={}
    for mode,panel in data07(D11):
        features=np.concatenate((panel['ten'],u[mode].astype(float),panel['eleven']),axis=2)
        y=next(tensors(features))[1]
        data[mode]=y.transpose(0,1,2,5,3,4,6).reshape(680,4,-1)
    return data
def train_map(q,log):
    x=data_map(q);data=outputs();Y=data['native'].mean(1)
    i=np.arange(680);f=np.tile(fam(q).repeat(4),2)
    yhat={k:np.zeros_like(Y) for k in [*x,'wrong','one','k16','opposite','same']}
    masks={};sign=np.random.default_rng(4511).choice([-1,1],85).repeat(4)
    for m,(method,z) in enumerate(x.items()):
        K=z@z.T
        for family in np.unique(f):
            test=i[f==family];train=i[(i<340)&(f!=family)]
            def fit(a,b,target):
                G=K[np.ix_(a,a)];A=G+np.eye(len(a))*.25*max(G.trace()/len(a),1.e-15)
                w=np.linalg.solve(A,target)
                return K[np.ix_(b,a)]@w,w
            yhat[method][test],w=fit(train,test,Y[train])
            if method!='pair':continue
            yhat['wrong'][test]=fit(train,test,Y[train]*sign[train,None])[0]
            for typ in (0,1):
                b0=test[test%2==typ]
                for k in ('opposite','same'):
                    a=train[(train%2==typ)==(k=='same')]
                    yhat[k][b0]=fit(a,b0,Y[a])[0]
            W=z[train].T@w
            eq(z[test]@W,yhat['pair'][test])
            rank=np.argsort(-np.linalg.norm(W[:,:10],axis=1)*np.linalg.norm(z[train],axis=0),kind='stable')
            masks[str(family)]=rank[:16].tolist()
            for count,k in [(1,'one'),(16,'k16')]:
                idx=rank[:count];yhat[k][test]=z[test][:,idx]@W[idx]
        log(method,m+1,8)
    return data,yhat,masks
def analyze(q,log):
    y,est,masks=train_map(q,log)
    rows=[];sumry={};tab=[]
    for mode,a in y.items():
        for j,frame in enumerate(FRAMES):
            for p,part in enumerate(['flower','fruit']):
                for r,reg in enumerate(['taxon','common']):
                    i=np.arange(85)*4+j*340+2*p+r
                    for space,c in [('ten',slice(10)),('trio',slice(10,13)),('white9998',slice(13,14)),('eleven',slice(14,None))]:
                        t=a[i,:,c]
                        label='_'.join([mode,frame,part,reg,space])
                        rep=sumry[label]={}
                        base=norm(t);Y=t.mean(1,keepdims=True)
                        err={k:norm(t-x[i,None,c]) for k,x in est.items()}
                        ceiling=ratio(base-norm(t-Y),base,fam(q))
                        for k,e in err.items():
                            R=ratio(base-e,base,fam(q));eq(R[0],score0(t,est[k][i,None,c]))
                            gain={g:ratio(err[g]-e,base,fam(q)) for g in ['length','energy','spelling','wrong']}
                            ok=R[0]>.1 and all(v[0]>=.05 and v[1]>0 for v in gain.values())
                            rep[k]=dict(R=R,oracle=ceiling,gains=gain,passed=bool(ok))
                            tab.append(dict(panel=label,method=k,R=R[0],lower=R[1],upper=R[2],maxShared=ceiling[0],
                                  minGain=min(v[0] for v in gain.values()),minLo=min(v[1] for v in gain.values()),passed=bool(ok)))
                        if space=='ten':
                            for idx in range(85):
                                rows.append(dict(case=label+'_'+str(idx),family=fam(q)[idx],den=base[idx],
                                  **{k:v[idx] for k,v in err.items()}))
    log('score',7,8)
    path=MD/'forecast.npz'
    if not path.exists():np.savez(path,**est)
    with np.load(path) as data:
        need(all(np.array_equal(data[k],v) for k,v in est.items()),'predictions')
    log('finished',8,8)
    return dict(masks=masks,results=sumry),rows,tab
if __name__=='__main__':stage11(MAP,analyze,MAPRULE)
