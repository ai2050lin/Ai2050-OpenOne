"""Exploratory, leave-family-out: use pooled cached states, no tested-pair scores/gradients as input."""
from p4585_measure import *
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
    for layer in (8,14):
        raw=np.load(CA/f'h{layer}.npy',mmap_mode='r')
        def state(i):return un(raw[off[i]:off[i]+lengths[i]]).astype(float)
        def cov(i,j):
            x,y=state(i),state(j)
            def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
            z=unit(x)@unit(y).T
            return [z[-1,-1],z.mean(),z.max(),z[0,0],unit(x.mean(0))@unit(y.mean(0)),np.linalg.norm(x[-1]),np.linalg.norm(y[-1])]
        feat.append(np.array([[[cov(aa[2*i],aa[2*j+1])for j in [i,i^1]]for i in [0,1]]for aa in pick]))
    kr=np.load(GR/'kernel.npz');out={}
    for arm in ARMS:
        k=kr[arm] if arm=='restricted'else kr[arm][:,::6]
        y=relative(k*.5/k[:,[0,1],[0,6]][:,:,None])[:,:,[3,9]]
        for i in range(4):
            ff=np.concatenate(feat[:i],-1) if i else np.ones((96,2,2,1))
            preds=[]
            for j in sel:
                train=family!=family[j]
                X=ff[train].reshape(-1,ff.shape[-1]);target=y[train].flatten()
                mu=X.mean(0);sd=X.std(0).clip(min=1.e-8);X=(X-mu)/sd
                w=np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@(target-target.mean()))
                preds.append((ff[j]-mu)/sd@w+target.mean())
            out[arm+str(i)]=np.stack(preds)
    np.savez(R85/'early.npz',**out)
    save(R85/'early.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),rule='LOFO kernel approximation. Genus pairs same white, no within-family labels. Intercept, lexical, lexical+8, lexical+8+14. Exploratory.',file=sha(R85/'early.npz')))
if __name__=='__main__':predict()
