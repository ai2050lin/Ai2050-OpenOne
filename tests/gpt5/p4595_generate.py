"""Input-only recurrent predictors, all descriptors learned on dev families."""
from p4595_gpu import *
import scipy.sparse as sp
import scipy.linalg as sla
def center(x):
    x=x.astype(np.float64);return x-x.mean(-1,keepdims=True)
def norm(x):return x/np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))
def pc(k,n):
    k=k.astype(float)
    k-=k[:,:n].mean(1,keepdims=True);k-=k[:n].mean(0,keepdims=True)
    v,u=sla.eigh(k[:n],subset_by_index=(n-192,n-1))
    return k@(u/np.sqrt(v.clip(min=1.e-8)))
def features(rows,n,em):
    E=norm(em['E']);lookup={v:i for i,v in enumerate(em['ids'])}
    voc={};rr=[];cc=[];vv=[]
    x=[[] for _ in range(5)];controls=[]
    for i,r in enumerate(rows):
        ids=r['ids'];name=ids[5:-7];L=len(name);post=ids[-7:]
        z=E[[lookup[j]for j in name]]
        for bucket,a in zip(x,[z[0],z[-1],z.sum(0),(.65**np.arange(L)[::-1])@z,E[[lookup[j]for j in post]].sum(0)]):bucket.append(norm(a))
        s=r['text'].split('\n')[2].lower()
        vals=[('g',r['genus']),('f',name[0]),('l',name[-1])]+[('u',j)for j in name]+[('b',*j)for j in zip(name,name[1:])]+[('c',s[j:j+3]) for j in range(len(s)-2)]
        for v in vals:rr.append(i);cc.append(voc.setdefault(v,len(voc)));vv.append(1./np.sqrt(len(vals)))
        controls.append([r['form'],L/5,*[float(L==u)for u in range(2,12)]])
    base=sp.csr_matrix((vv,(rr,cc)),shape=(len(rows),len(voc)))
    C=np.array(controls)
    raw=(base@base[:n].T).toarray()+.12*C@C[:n].T
    gram=lambda w:np.asarray(w,dtype=np.float32)@np.asarray(w[:n],dtype=np.float32).T
    inp=sum(f*gram(w)for f,w in zip([.15,.15,.45,.25],x))+.12*C@C[:n].T
    q=gram(x[-1])
    return [(pc(k,n),pc(k+q*.5,n))for k in (raw,inp)]
def ridge(x,y,i):
    x0=x[i];a=x0.mean(0);b0=y.mean(0);x0=x0-a
    reg=1.5*len(y)/1740
    W=sla.solve(x0.T@x0+np.eye(len(a))*reg,x0.T@(y-b0),assume_a='pos')
    return (x-a)@W+b0,int((len(a)+1)*W.shape[1])
def scale(x,n):
    u=x-x[:n].mean(0)
    return u/max(1e-7,np.sqrt((u[:n]**2).sum(1).mean()))
def build(train,obs=None,replace=None):
    rows,cases=read95('dev');test,cc=read95('test')
    n=len(rows);k=len(cases)
    need(not {r['family'] for r in rows}&{r['family']for r in test},'family leakage')
    a,w=[np.array([c[v]for c in cases]+[c[v]+n for c in cc])for v in 'ab']
    fi=np.arange(k*9).reshape(k,9)[:,:4].flatten()
    def mix(x,p):
        b0=np.array(p[:9])[None,:,None]
        return ((1-b0)*x[a,None]+b0*x[w,None]).reshape(len(a)*9,-1)
    def joint(xs):return np.concatenate(xs,1)
    sets=features(rows+test,n,np.load(train/'embed.npz'))
    tr=np.load(train/'trace.npz')
    out={};params=[];mse=[]
    for mode in range(5):
        X,U=sets[int(mode>0)];X,U=scale(X,n),scale(U,n)
        count=0;mem={};ques={}
        for l in (8,20,26,32):
            for nm,dict0,base in [('m',mem,X),('q',ques,U)]:
                if nm=='q' and l>20:continue
                last={20:8,26:20,32:26}.get(l)
                Z=joint([base,scale(dict0[last],n)*.25])if last else base
                name=nm+str(l)
                val,cnt=ridge(Z,center(tr[name]).reshape(n,-1),slice(0,n));count+=cnt
                if mode==4:out[name]=val[n:].copy()
                if replace in ('source',name):
                    val[n:]=center(obs[name]).reshape(len(test),-1)
                dict0[l]=val
        q0=mix(U,q95);m0=mix(U,m95)
        q1=mix(scale(ques[20],n),q95)
        # H2 accesses only the later source and prompt. No q-side skip connection.
        prev=None;loss=[]
        for l,h in [(20,26),(26,32),(32,40)]:
            pieces=[]
            m1=mix(scale(mem[l],n),m95)
            if mode!=2:pieces.extend([q0,.25*q1])
            if mode!=1:pieces.extend([m0,.25*m1])
            if prev is not None:pieces.append(.3*scale(prev,k*9))
            if mode==4:
                r=q1.reshape(-1,7,11).mean(1)if prev is None else scale(prev,k*9)
                v=joint([m1*r,(r-m1)**2,(q0[:,:48]-m0[:,:48])**2])
                pieces.append(.12*scale(v,k*9))
            design=joint(pieces)
            need(design.shape[1]<=640,'budget')
            name='y'+str(h)
            y=center(tr[name][:,:4]).reshape(-1,11)
            prev,cnt=ridge(design,y,fi);count+=cnt
            loss.append(float(np.mean((prev[fi]-y)**2)))
            if replace==name and h!=40:prev[k*9:]=center(obs[name][:,:9]).reshape(-1,11)
            out[f'H{mode}_{h}']=prev[k*9:].reshape(len(cc),9,11)
        params.append(count);mse.append(loss)
        print(mode,count,loss,flush=True)
    for mode in range(4):
        y=out[f'H{mode}_40']
        need(np.max(abs(y[:,0]-y[:,1]-y[:,2]+y[:,3]))<1e-9,'additivity')
    need(all(np.isfinite(v).all()for v in out.values()),'finite')
    return out,params,mse
def seal95():
    guard95();train=validate95('dev1')
    need(not (D/'seal.json').exists()and not (D/'test1').exists(),'already sealed')
    pred,params,mse=build(train)
    np.savez(D/'pred.npz',**pred)
    files=[D/x for x in ['panel.json','protocol.md','formula.md','pred.npz']]+[train/x for x in ['embed.npz','trace.npz','index.json']]+[Path(__file__)]
    save(D/'seal.json',dict(inputs={str(f.resolve().relative_to(ROOT).as_posix()):sha(f)for f in files},time=clock(),params=params,training=mse))
if __name__=='__main__':seal95()
