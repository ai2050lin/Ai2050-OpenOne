"""Exploratory, leave-family-out: use pooled cached states, no tested-pair scores/gradients as input."""
from p4585_measure import *
def cpu(path):return t.load(path,map_location='cpu',weights_only=True)
@t.no_grad()
def roll85(h,idx,mode):
    old=cpu(TR/'basis.pt');end=cpu(R83/'axis1/local/basis.pt')
    I=old['U'];O,sd,bias=[(end if mode=='SE' else old)[k] for k in ('U','sd','bias')]
    net=cpu(R85/'cross1/local'/f'{mode}.pt')
    v=t.tensor(idx);first=padded((h-old['x0'])@I,v)
    i=t.arange(11);dist=i[:,None]-i;prior=((dist-1)*np.log(.65)).masked_fill(dist<=0,-1.e4)
    z=t.zeros_like(first)
    for j in range(12):
        x=F.layer_norm(first+(z@(O.T@I)if mode=='SE'else z),(256,))
        q,k=(x@net['qk'][j]).chunk(2,-1)
        c=((prior+q@k.transpose(-2,-1)/32**.5).softmax(-1)@x)*(i[:,None]>0)
        g,u=(x@net['paths'][j]).chunk(2,-1)
        z+=sd[j]*(t.cat([x,c],-1)@net['direct'][j]+(F.silu(g)*u)@net['mix'][j])
    return (h+bias.sum(0)+z[v]@O.T).numpy()
def predict():
    m=jsonread(MAT);q=jsonread(PA);sel=m['selected'];family=np.array([z[0]['family']for z in m['examples']])
    pick=np.array(m['oldIndex'])[:,None]*8+np.array([0,2,4,6])
    lengths=valid(q['rows']).sum(1);off=lengths.cumsum()-lengths;feat=[]
    def fs(i):return [q['rows'][i]['ids'][q['rows'][i]['pos'][4]:q['rows'][i]['pos'][6]],q['plants'][i//4]['names'][(i//2)%2].lower()]
    def lex(i,j):
        x,a=fs(i);y,c=fs(j)
        def grams(s):return {s[u:u+3]for u in range(len(s)-2)}
        def jac(a,b):return len(a&b)/max(len(a|b),1)
        return [len(x),len(y),jac(set(x),set(y)),x[-1]==y[-1],jac(grams(a),grams(c))]
    feat.append(np.array([[[lex(aa[2*i],aa[2*j+1])for j in [i,i^1]]for i in [0,1]]for aa in pick],float))
    ind=pick.flatten();idx=valid(q['rows'])[ind]
    def raw8(k):
        raw=np.load(CA/f'h{k}.npy',mmap_mode='r')
        return np.concatenate([un(raw[off[i]:off[i]+lengths[i]])for i in ind])
    H=t.tensor(raw8(8));truth=raw8(14)
    ids=np.repeat(ind,lengths[ind]);den=np.square(truth-H.numpy()).sum()
    rates={}
    for layer in (8,14,'SS','SE'):
        arr=roll85(H,idx,layer) if isinstance(layer,str)else raw8(layer)
        if isinstance(layer,str):rates[layer]=float(1-np.square(truth-arr).sum()/den)
        states={i:arr[ids==i].astype(float)for i in ind}
        def state(i):return states[i]
        def cov(i,j):
            x,y=state(i),state(j)
            def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
            z=unit(x)@unit(y).T
            return [z[-1,-1],z.mean(),z.max(),z[0,0],unit(x.mean(0))@unit(y.mean(0)),np.linalg.norm(x[-1]),np.linalg.norm(y[-1])]
        feat.append(np.array([[[cov(aa[2*i],aa[2*j+1])for j in [i,i^1]]for i in [0,1]]for aa in pick]))
    print(rates)
    kr=np.load(R85/'grad2/local/kernel.npz');out={}
    for arm in ARMS:
        k=kr[arm] if arm=='restricted'else kr[arm][:,::6]
        y=relative(k*.5/k[:,[0,1],[0,6]][:,:,None])[:,:,[3,9]]
        for name,indices in dict(lex=[0],hs8=[0,1],true14=[0,1,2],SS=[0,1,3],SE=[0,1,4]).items():
            ff=np.concatenate([feat[u] for u in indices],-1)
            preds=[]
            for j in sel:
                train=family!=family[j]
                X=ff[train].reshape(-1,ff.shape[-1]);target=y[train].flatten()
                mu=X.mean(0);sd=X.std(0).clip(min=1.e-8);X=(X-mu)/sd
                w=np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@(target-target.mean()))
                preds.append((ff[j]-mu)/sd@w+target.mean())
            out[arm+name]=np.stack(preds)
    np.savez(R85/'bridge.npz',**out)
    save(R85/'bridge.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),rates=rates,file=sha(R85/'bridge.npz')))
def evaluate():
    fc=np.load(R85/'bridge.npz');sc=np.load(R85/'combined/scores.npz')
    m=jsonread(MAT);clean=np.array([all(not z['train'] for z in m['examples'][j])for j in m['selected']])
    out={}
    for arm in ARMS:
        target=relative(margin(sc[arm][:,:,0])-margin(sc['base'])[:,None])[:,:,[3,9]]
        def gap(z):return z[...,0]-z[...,1]
        stats=out[arm]={}
        for panel,idx in [('all',np.ones(26,bool)),('outside',clean)]:
            f=stats[panel]={}
            g=gap(target)[idx];n=len(g)
            for feat in ['lex','hs8','true14','SS','SE']:
                pred=fc[arm+feat];p=gap(pred)[idx]
                v=f[feat]=dict(n=n,hit=interval(((1+np.sign(g*p))/2).mean(1),np.arange(n)),
                    mse=float(np.mean((target[idx]-pred[idx])**2)),gapMSE=float(np.mean((g-p)**2)),
                    R=float(1-np.sum((g-p)**2)/np.sum(g**2))if (abs(g)>1.e-6).any() else None)
                if feat=='SE':
                    v['deltaSS']=interval((((g-gap(fc[arm+'SS'])[idx])**2-(g-p)**2)).mean(1),np.arange(n))
            print(arm,panel,[(k,round(v['hit']['value'],3),v['R']) for k,v in f.items()])
    save(R85/'bridge_score.json',out)
if __name__=='__main__':predict();evaluate()
