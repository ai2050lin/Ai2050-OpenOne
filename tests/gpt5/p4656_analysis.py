"""Squared errors in the full native geometry. No coordinates selected on the test set."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from p4656_predict import *
from p4653_geometry import bootstrap
methods2=methods+['copy7','delta8']
branches=['gate','up','product','attention','joint']
languages=['english','chinese']
M=np.eye(4)
contrast=np.stack([M[j]-M[i] for i,j in edges])
diff=np.array([[1,-1,-1,1.]])
components={'state':M,'single':contrast,'det':contrast[:2],'adj':contrast[2:],'interaction':diff}
group=np.unique(g)
avg=np.stack([(g==k)/(g==k).sum()for k in group])
draws=np.random.default_rng(4656).multinomial(len(group),np.ones(len(group))/len(group),size=5000)/len(group)
def ci(v):
    x=avg@v
    return np.round([x.mean(),*np.percentile(draws@x,[2.5,97.5])],6).tolist()
def rec(target,error):
    den,num=avg@target,avg@error
    assert den.mean()>1e-14 and np.all(draws@den>0)
    return np.round([1-num.mean()/den.mean(),*np.percentile(1-(draws@num)/(draws@den),[2.5,97.5])],6).tolist()
def inputs(tag,n):
    p=B/(tag[0]+str(n))
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    return p
def lengths(tg):
    r=read(B/(tg+'.json'))
    size=np.array([len(x['ids'])for x in r[360::4]]).reshape(2,38)
    return (size==size[:,match]).all(0)
def centered(h):
    return h-h.mean(0,keepdims=True)-h.mean(2,keepdims=True)+h.mean((0,2),keepdims=True)
def diag(h):return h[np.arange(38),:,np.arange(38),:]
def metric(a,c):return np.einsum('ij,njk,ik->n',c,a,c)/len(c)
def align(x,m):
    # dot over all four frames or a change, subtract within-language mean per frame
    a,b,c=[centered(z.reshape(38,4,38,4))for z in (x[:152,:152],x[152:,152:],x[:152,152:])]
    out={}
    for key,mat in components.items():
        aa,bb=metric(diag(a),mat),metric(diag(b),mat)
        def fn(idx):
            d=metric(c[np.arange(38),:,idx,:],mat)
            return d/np.sqrt(aa*bb[idx]).clip(1e-18)
        u=fn(np.arange(38));v=fn(match)
        out[key]=dict(true=ci(u),wrong=ci(v),gain=ci(u-v),length=bootstrap((u-v)[m],g[m]))
    return out
def decomp(h):
    z=h.reshape(38,4,38,4)
    all0=np.trace(h)/152
    public=h.mean()
    obj=diag(z).mean()-public
    frame=np.trace(z.mean((0,2)))/4-public
    inter=all0-public-obj-frame
    assert min(obj,frame,inter)>-1e-6*all0
    return np.array([public,obj,frame,inter])/all0
def predict(tag):
    p=inputs(tag,2)
    w=np.load(B/(tag+'_W.npy'))
    assert np.max(abs(w.sum(-1)-1))<1.e-8
    planes=np.zeros((5,304,360))
    for i in range(4):planes[:,i::4,i::4]=w[:,i]
    testG=np.eye(664)[360:]
    transform=np.broadcast_to(testG,(5,304,664)).copy()
    transform[:,:,:360]-=planes
    m=lengths(tag)
    output={'matchedN':int(m.sum()),'matchedBlocks':len(set(g[m]))}
    energy={}
    for j,branch in enumerate(branches):
        old=np.load(p/f'g7_{j}.npy')
        base=old[2:].mean(0)
        for k in blocks[1:]:
            file=np.load(p/f'g{k}_{j}.npz')
            G=file['G'];cross=file['cross'][2:].mean(0)
            A=G[2:].mean(0);resid=A+base-cross-cross.T
            target=A[360:,360:];left=transform[-1]
            errors=list((transform@A)@transform.transpose(0,2,1))+[resid[360:,360:],left@resid@left.T]
            results={'align':align(target,m)}
            for n,lang in enumerate(languages):
                a=slice(n*152,(n+1)*152)
                total=target[a,a].reshape(38,4,38,4)
                e=[h[a,a].reshape(38,4,38,4)for h in errors]
                z={'energy':decomp(target[a,a]).tolist()}
                for center in (False,True):
                    t0=diag(centered(total)if center else total)
                    E=[diag(centered(v)if center else v) for v in e]
                    for key,c in components.items():
                        name=('ind_'if center else '')+key
                        raw=metric(t0,c)
                        vals=np.stack([metric(v,c)for v in E])
                        assert vals.min()>-1e-5
                        z[name]={r:rec(raw,y)for r,y in zip(methods2,vals)}
                        if key=='single':
                            for i in [0,1,2,5]:
                                z[name]['vs_'+methods2[i]]=rec(raw,raw+vals[4]-vals[i])
                        energy[f'{branch}_{k}_{lang}_{name}']=np.vstack([raw,vals])
                results[lang]=z
            output[f'{branch}{k}']=results
        print(time.strftime('%T'),tag,branch,output[f'{branch}13']['english']['single']['hs8'],flush=True)
    np.savez(B/(tag+'_errors.npz'),**energy)
    y=np.load(p/'y.npy').astype(float);cost=np.delete(y,1,-1).max(-1)-y[:,:,1]
    gold=np.array([d['gold']for d in ds])
    for i,lang in enumerate(languages):
        a=slice(i*38,(i+1)*38)
        truth=cost[90:][a]
        pred=(w[:,:,a,:]@cost[:90].T[None,:,:,None]).squeeze(-1).transpose(0,2,1)
        ae=abs(pred-truth).mean(-1)
        output[lang]=dict(accuracy=(y[90:][a].argmax(-1)==gold[:,None]).sum(0).tolist(),
            MAE={k:ci(v)for k,v in zip(methods,ae)},vsMean=ci(ae[0]-ae[-1]),
            rice=truth[20].tolist(),predRice=pred[-1,20].tolist())
    write(B/(tag+'_predictions.json'),output)
if __name__=='__main__':
    import sys
    for t in sys.argv[1:]or tags:predict(t)
