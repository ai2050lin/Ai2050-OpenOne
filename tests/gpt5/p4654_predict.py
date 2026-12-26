from p4654_panel import *
from p4653_geometry import normalized,bootstrap
def gap(y):return np.delete(y,1,-1)-y[...,1,None]
def window(cost,sim):
    # [direction,A/B/C,language,frame]. Baseline blue questions are marked separately.
    rat=np.full_like(sim,np.inf,dtype=float)
    np.divide(cost,sim,out=rat,where=sim>0)
    lo=rat[:,0].max((1,2)).clip(0);hi=rat[:,1:].min((1,2,3))
    possible=(lo<hi)&np.isfinite(lo)
    dose=np.zeros(len(lo))
    for i in np.where(possible)[0]:
        dose[i]=(max(lo[i],1e-6)*hi[i])**.5 if np.isfinite(hi[i])else 1.25*lo[i]
    return np.stack([lo,hi,dose],-1)
def xyz(q):return np.array([[o[k]for k in 'abc']for o in q['dirs']])
def predict(tg):
    q=read(O53/'qualification.json');idx=xyz(q)
    r=O53/(tg[0]+'1');old=read(O53/(tg+'.json'))
    tr=np.load(O53/(tg[0]+'2b/learn.npz'))['ii']
    assert len(tr)==90 and not set(tr)&set(idx.flatten())
    center=np.array([not o['heldout']for o in q['items']])
    def X(h):return np.load(r/('h%d.npy'%h))[:-2,0].reshape(139,3,2,-1).astype('d')
    y=np.load(r/'y.npy')[:-2].reshape(139,3,2,11).astype('d')
    g=gap(y);label=np.concatenate([g,g.max(-1,keepdims=True)],-1)
    h=X(8);z=normalized(h-h[center].mean(0))
    sim=(z[idx]*z[idx[:,0],0,0][:,None,None,None,:]).sum(-1)
    out=dict(sim=sim,idx=idx,train=tr)
    names=['mean','form','h0','h8','prefix','tail','mix']
    for k in names:
        if k in ('prefix','tail','mix'):
            p={'prefix':label,'tail':label[:,:,::-1],'mix':label.mean(2,keepdims=True).repeat(2,2)}[k]
        else:
            p=np.zeros_like(label)
            h=X(int(k[1:]))if k.startswith('h')else None
            for l in range(3):
                rr=old[l*2:-2:6]
                parts=[v['ids'][v['start']:v['end']]for v in rr]
                tok=sorted(set(sum(parts,[])))
                bag=normalized(np.array([[v.count(a)for a in tok]for v in parts],float))
                first=np.array([[v[0]==a for a in tok]for v in parts],float)
                lens=np.eye(max(map(len,parts)))[np.array(list(map(len,parts)))-1]
                form=normalized(np.concatenate([bag,first,lens],1))
                Y=label[tr,l].mean(1)
                for j in range(2):
                    u=form if h is None else normalized(h[:,l,j]-h[tr,l,j].mean(0))
                    W=np.linalg.solve(u[tr]@u[tr].T+.5*np.eye(len(tr)),u[tr]@u.T).T
                    W+=(1-W.sum(1,keepdims=True))/len(tr)
                    p[:,l,j]=Y.mean(0) if k=='mean' else W@Y
        out[k]=p
        out[k+'_bounds']=window(p[idx][...,-1],sim)
    fx=np.load(O53/(tg[0]+'3/effects.npz'))['y'][:,:,:2].astype('d')
    out['curves']=np.stack([fx,fx[:,:,::-1],fx.mean(2,keepdims=True).repeat(2,2)])
    f=B/(tg+'_forecast.npz');np.savez(f,**out);return f
if __name__=='__main__':
    check_write(B,20<<20)
    assert not (B/'pred.json').exists() and not (B/'q1').exists()
    fs=[predict(t)for t in tags]+[B/'seal.json',Path(__file__)]
    write(B/'pred.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    print(time.strftime('%F %T'),sha(B/'pred.json'))
