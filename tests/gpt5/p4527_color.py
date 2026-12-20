"""Measure residual explanatory gains available from single-name activations only."""
import p4524_base
from p4527_behavior import *
K27=['zero','chars','lexical','hidden','residual','shuffled','direct','scalar','timeline']
def kernels27(train,test,log):
    merged=[]
    for a in (0,1):
        ll=lex27(train,a);rr=lex27(test,a)
        merged.append({k:np.vstack([kernel27(ll[k],ll[k]),kernel27(rr[k],ll[k])]) for k in LEX27 if k not in ('unigram','quad')})
    internal={}
    for j,(tag,l,p)in enumerate(SITES27):
        h=unit23(np.concatenate([state27(m,l,p) for m in (train,test)]))
        for a in (0,1):
            for o in (0,1):
                u=h[:,a,o];internal.setdefault((a,o),[]).append(u@u[:len(train['a'])].T)
        log(tag,j+1,20)
    return merged,internal
def system27(C,kernels):
    n=len(C);scaled=[]
    for k in kernels:
        G=C@k[:n]@C.T
        scale=np.trace(G)/n
        if scale>1.e-12:scaled.append(k/scale)
    K=np.mean(scaled,0);B=K@C.T
    return np.linalg.solve((C@B[:n]+np.eye(n)).T,B.T).T@C
def predict27(train,test,q,log):
    z0,w0=obs27(train,q);z,w=obs27(test,q)
    n=len(z0);C,_=contrast23(train,list(range(n)))
    rotation=np.arange(n)
    for _,g in bygen17(train,range(n)):rotation[g]=np.roll(g,1)
    lex,hid=kernels27(train,test,log)
    lens,_=lens14.native_weights(q)
    cuts=[]
    for ix,l in enumerate(CUT26):
        X=[]
        for p in (0,3):
            raw=state27(test,l,p).astype(np.float32).reshape(-1,5120)
            X.append(clr26(lens(raw).reshape(len(z),2,2,11).astype(float)))
        cuts.append(np.stack(X))
        log('lens'+str(l),ix+6,20)
    terminal=lens(state27(test,40,3).astype(np.float32).reshape(-1,5120)).reshape(len(z),2,2,11)
    actual=np.load(test['d']/'scores.npy')[:,:11].reshape(terminal.shape)
    anchor=float(abs(terminal-actual).max())
    def rank(x):return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
    match=float((rank(terminal)==rank(actual)).mean())
    need(match>=.995 and anchor<=.15,'native lens')
    T=np.stack(cuts);D=np.diff(T[:,1],axis=0)
    N=np.diff(T[:,0],axis=0,prepend=np.zeros_like(T[:1,0]))
    joined=np.moveaxis(np.concatenate([D,N]),0,-1)
    P=np.load(F26/'local/panel.npz');result={}
    need(np.array_equal(train['idx'],P['train']),'old fit roster')
    for a,k in enumerate(['science','alias']):
        A=system27(C,[lex[a]['chars']]);L=system27(C,lex[a].values())
        for s in (0,1):
            pred=[];label=k+('_cross'if s else '_same')
            for o in (0,1):
                H=system27(C,hid[a,o]);Y=z0[:,a^s,1-o];rl=L@Y
                yr=Y[rotation];rr=L@yr
                X=z[:,a,o]
                key=label+'_'+str(o)
                V=[np.zeros_like(X),A[n:]@Y,rl[n:],H[n:]@Y,rl[n:]+H[n:]@(Y-rl[:n]),
                   rr[n:]+H[n:]@(yr-rr[:n]),X,X*float(P[key+'_scalar'][0]),joined[:,a,o]@P[key+'_timeline']]
                # All genus differences cancel the constant offset. No target cohort means used.
                pred.append(np.stack(V,-1))
            result[label]=np.stack(pred,1)
            log(label,16+2*a+s,20)
    return result,dict(max=anchor,agree=match)

def color27(q,log):
    need(book(G27)['scopePass'],'format')
    train=bundle27('train');test=bundle27('fresh')
    need(not {r['family']for r in train['a']}&{r['family']for r in test['a']},'family')
    P,anchor=predict27(train,test,q,log)
    z,w=obs27(test,q);rows=[];cases=[];checks={}
    h=K27.index('residual');l=K27.index('lexical');r=K27.index('shuffled')
    i,j=test['pairs'].T
    for k,V in P.items():
        dest=int(k.startswith('alias'))^int(k.endswith('cross'))
        Y=z[:,dest,::-1]
        error=V-Y[...,None]
        loss=((error[i]-error[j])**2).mean((1,2))
        for scope,mask in test['masks'].items():
            if not mask.any():continue
            avg,count=draws26(test,test['pairs'][mask])
            mse=avg(loss[mask]);R=1-mse/mse[:,0,None]
            for g,tag in enumerate(K27):
                d=dict(task=k,scope=scope,method=tag,**count)
                for name,v in [('R',R[:,g]),('gain',R[:,g]-R[:,l]),('rotation',R[:,g]-R[:,r])]:ci21(d,name,v)
                rows.append(d)
                if k.endswith('cross')and g==h and scope in ('clean','weak','newGenus'):
                    checks[k+scope]=bool(count['genera']>=20 and count['families']>=10 and d['R']>.1 and d['gain']>.05 and d['gainLo']>0 and d['rotation']>0)
        for ix,(a,b)in enumerate(test['pairs']):
            t,u=test['a'][a],test['a'][b]
            cases.append(dict(task=k,A=t['taxon'],B=u['taxon'],weak=test['masks']['weak'][ix],clean=test['masks']['clean'][ix],
                **{tag:loss[ix,g]for g,tag in enumerate(K27)}))
    archive20(Y27,pairs=test['pairs'],**P)
    log('paired differences',20,20)
    return dict(anchor=anchor,models=K27,checks=checks,passed=bool(len(checks)==6 and all(checks.values())),
      limit='Within-genus score differences, not reference color accuracy. The lexical and internal estimates share the 155 development species, and the residual fit uses in-sample errors. Rotation is a negative control, not a p-value. The scalar and direct use terminal source scores, never terminal target.'),cases,rows
if __name__=='__main__':
    stage27(Y27,color27,DESIGN27['prediction'],[N27,G27,V27,M27],['p4527_mechanism.py','p4527_capture.py','p4527_behavior.py','p4514_color.py','p4526_forecast.py'])
