"""Cross-family name mapping, without aligning held samples by true plant identity."""
from p4511_map import *
AL11=BASE11/'aliases'
RULEN=dict(goal='Does learning an alias map on card examples in other families align different names and forecast cross-register color response? Exposed. No training from held genus or family.',
    retrieval='Per part and query register, training-center unit feature maps, ridge .25 between names on other-family card, score every held query independently against the two opposite-register candidates. Direction accuracy and 4/4 per genus. Also direct centered similarity. A second ridge maps within-genus query differences to other-register color contrasts. Do not take observed donor heads of target register as inputs for forecasts.',
    methods='hs14 mean name, hs26 end, concatenated B28/30 head, joint equal-weight kernels of those three. Controls raw hs0 name embedding, spelling trigrams, token count, head energy, and wrong-species mapping. Primary joint. No model selection from scores.',
    criteria='Lookup >=43/85 strict, >=11/21 stable, >=.10 gain in individual accuracy with lower>0 vs direct joint and all listed controls, both parts and frames. Forecast ten-color R>.10 gain>=.05 lower>0 vs controls on both parts, frames, precisions and registers. Family draws 4000 seed4475. Null shift or failure does not disprove nonlinear or restricted recognition.')
def features11(q):
    rows=testrows(q)
    tri=[]
    for v in rows:
        name='#'+v['noun'].casefold()+'#'
        tri.append({name[j:j+3] for j in range(len(name)-2)})
    lut={t:i for i,t in enumerate(sorted(set.union(*tri)))}
    X=np.zeros((N,len(lut)))
    for j,set0 in enumerate(tri):X[j,[lut[k] for k in set0]]=1.
    yield 'spelling',predict.gram(X)
    length=np.array([len(r['spans']['N']) for r in rows])
    yield 'length',np.exp(-abs(length[:,None]-length[None,:]))
    h=[f64(np.load(probe.D/f'head{l}.npy')[:,0,:128]).astype(float) for l in [28,30]]
    e=np.column_stack([np.linalg.norm(v,axis=1) for v in h])
    yield 'energy',predict.gram(e)
    yield 'embedding',predict.gram(f64(load_trace(0)['name']))
    k=predict.gram(np.column_stack(h));yield 'head',k
    a=predict.gram(f64(load_trace(14)['name']));yield 'name14',a
    v=predict.gram(f64(load_trace(26)['end']));yield 'end26',v
    yield 'joint',(a+k+v)/3
def centered11(K,train,test):
    a=K[np.ix_(train,train)];b0=K[np.ix_(test,train)]
    g=a.mean(0);c=g.mean()
    return a-g[:,None]-g[None,:]+c,b0-g[None,:]-b0.mean(1,keepdims=True)+c
def solve(K,method,q,goal):
    # row index for unedited natural questions. Register 0=taxon, 1=common.
    f=fam(q);result=np.zeros((N,3));output=np.zeros((680,2,10))
    for part in [0,1]:
        for query in [0,1]:
            for family in np.unique(f):
                a=np.flatnonzero(f!=family);b0=np.flatnonzero(f==family)
                train=(a[:,None]*8+4*part+query+np.array([0,2])).ravel()
                test=(b0[:,None]*8+4*part+query+np.array([0,2,680,682])).ravel()
                other=train^1;dest=test^1
                need(set(f[train//8]).isdisjoint(set(f[(dest%680)//8])),'family leakage')
                G,Q=centered11(K,train,test)
                _,Y=centered11(K,other,dest)
                W=np.linalg.solve(G+np.eye(len(train))*.25,Q.T).T
                diff=Y-Y[np.arange(len(dest))^1]
                result[test,0]=(W*diff).sum(1)
                result[test,1]=(W[:,np.arange(len(train))^1]*diff).sum(1)
                # Center each natural signature with the means of its register. No forced pairing.
                u=K[test,dest]-K[test,dest^2]
                v=K[np.ix_(train,dest)].mean(0)
                result[test,2]=u-v+v[np.arange(len(dest))^1]
                # B-A antisymmetric query. Learn the target on the opposite register.
                def delta(v):return v[1::2,1::2]+v[::2,::2]-v[1::2,::2]-v[::2,1::2]
                A=delta(G);B=delta(Q)
                sd=np.sqrt(np.maximum(A.diagonal(),1.e-12))
                A/=sd[:,None]*sd[None,:]
                testA=test[::2]
                ns=np.sqrt(np.maximum(2-2*K[testA,testA^2],1.e-12))
                B/=ns[:,None]*sd[None,:]
                weights=np.linalg.solve(A+np.eye(len(A))*.25,B.T).T
                qidx=a*4+part*2+(1-query)
                idx=testA//8*4+part*2+(1-query)
                output[idx,0]=weights@goal[qidx]
                output[idx,1]=-output[idx,0]
    return result,output
def evaluate_alias(q,log):
    y={k:v[...,:10] for k,v in outputs().items()};target=y['native'].mean(1)
    estimates={};margins={};tab=[];cases=[]
    for j,(key,K) in enumerate(features11(q)):
        a,b0=solve(K,key,q,target)
        margins[key]=a[:,0];estimates[key]=b0[:,0]
        if key=='joint':
            margins.update(wrong=a[:,1],direct=a[:,2])
            estimates['wrong']=b0[:,1]
        log(key,j+1,9)
    report={};forecast={};known=jt.rowsets(q);f=fam(q)
    original=testrows(q)
    ctrl=['embedding','spelling','energy','length','wrong']
    for j,frame in enumerate(FRAMES):
        for p,part in enumerate(['flower','fruit']):
            i=(680*j+np.arange(85)[:,None]*8+np.arange(4)+4*p).ravel()
            tag=frame+'_'+part
            acc={k:(np.where(abs(a[i])<1e-9,0,np.sign(a[i]))*.5+.5).reshape(85,4) for k,a in margins.items()}
            for k,v in acc.items():
                base={n:acc[n] for n in [*ctrl,'direct']}
                s=identity.summary(q,v,base,known)
                report.setdefault(tag,{})[k]=s
                tab.append(dict(panel=tag,kind='identity',method=k,strict=s['strict'],stable=s['known'],score=s['mean'][0],
                    lower=s['mean'][1],upper=s['mean'][2],qualified=s['qualified']))
            for idx in i:
                r=original[idx]
                cases.append(dict(case=r['case_id'],noun=r['noun'],**{k:a[idx] for k,a in margins.items()}))
            for reg,k0 in enumerate(['taxon','common']):
                idx=j*340+np.arange(85)*4+p*2+reg
                for mode,v in y.items():
                    t=v[idx];errors={k:norm(t-a[idx,None,:]) for k,a in estimates.items()}
                    code=mode+'_'+tag+'_'+k0
                    den=norm(t)
                    for k,e in errors.items():
                        R=ratio(den-e,den,f)
                        g={b0:ratio(errors[b0]-e,den,f) for b0 in ctrl}
                        ok=R[0]>.10 and all(v0[0]>=.05 and v0[1]>0 for v0 in g.values())
                        forecast.setdefault(code,{})[k]=dict(R=R,gains=g,qualified=bool(ok))
                        tab.append(dict(panel=code,kind='forecast',method=k,strict='',stable='',score=R[0],
                            lower=R[1],upper=R[2],qualified=bool(ok)))
    path=AL11/'local'/'forecast.npz'
    if not path.exists():np.savez(path,**estimates)
    data=np.load(path)
    for k,z in estimates.items():eq(z,data[k])
    log('score',9,9)
    return dict(lookup=report,forecast=forecast),cases,tab
if __name__=='__main__':stage11(AL11,evaluate_alias,RULEN)
