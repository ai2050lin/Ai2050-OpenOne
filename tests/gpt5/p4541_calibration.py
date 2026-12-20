"""Independent NumPy softmax replay (same rows, native GQA, RoPE already applied). Float readout."""
from p4541_route import *
def reader():
    from safetensors import safe_open
    lookup=read(MODEL/'model.safetensors.index.json')['weight_map']
    eps=read(MODEL/'config.json')['rms_norm_eps']
    p=read(R/'eval/offline_plan.json');cols=[i for k in p['choices'] for i in k]
    def get(key,idx):
        with safe_open(MODEL/lookup[key],framework='pt',device='cpu') as f:
            x=f.get_tensor(key)
            return x[idx].float().numpy() if idx else x.float().numpy()
    w=get('lm_head.weight',cols).T*get('model.norm.weight',None)[:,None]
    split=np.cumsum([len(a) for a in p['choices']])[:-1]
    def apply(v):
        from scipy.special import logsumexp
        h=unpack(v).astype(np.float32)
        L=(h/np.sqrt(np.mean(h*h,-1,keepdims=True)+eps))@w
        return np.stack([logsumexp(g,axis=-1)for g in np.split(L,split,axis=-1)],axis=-1)
    return apply
def checkHeads(z,idx,st,en,last):
    from scipy.special import softmax
    rows=[];cols=np.arange(64)
    for l in HEAD:
        raw=z['qkv'+str(l)]
        terms=[(0,'clean'),(3 if l==28 else 14,'V'),(2 if l==28 else 18,'K')]
        if l==28:terms.extend([(4,'KV'),(7,'last'),(8,'rest'),(5,'Q')])
        obs=z['post'+str(l)]
        for k,key in terms:
            den=0.;num=0.;worst=0.
            for off in range(0,len(idx),512):
                sl=slice(off,off+512);r=idx[sl];peer=np.arange(len(r))^1
                a=unpack(raw[sl]);q=a[:,0];K=a[:,1:65];V=a[:,65:]
                name=(cols>=st[r,None])&(cols<=en[r,None])
                if key=='Q':q=q[peer]
                if key in ('K','KV'):K=np.where(name[...,None],K[peer],K)
                if key=='last':name=cols==en[r,None]
                if key=='rest':name&=cols<en[r,None]
                if key in ('V','KV','last','rest'):V=np.where(name[...,None],V[peer],V)
                weights=softmax(np.where(cols>last[r,None],-np.inf,(K*q[:,None]).sum(-1)/np.sqrt(128.)),axis=-1)
                v=(V*weights[...,None]).sum(1);t=unpack(obs[sl,k])
                num+=sq(v-t).sum();den+=sq(t).sum()
                worst=max(worst,float(np.max(np.sqrt(sq(v-t)/sq(t)))))
            require(np.sqrt(num/den)<.01 and worst<.03,'QKV mismatch')
            rows.append(dict(L=l,arm=k,kind=key,rms=np.sqrt(num/den),worst=worst))
    return rows
def run(d,write):
    X=fields('eval');m=X['meta'];src=DIR/'source/local'
    idx,tags,z,v=measured(X,src)
    st,en=layout(X)[4:6];questions=meta()[1];end=np.array([questions[k]['pos'][-1]for k in m['qid']])
    replay=checkHeads(z,idx,st,en,end)
    print(now(),'QKV max',max(vv['worst']for vv in replay),flush=True)
    apply=reader();h=np.load(src/'h40.npy',mmap_mode='r')
    a=np.concatenate([apply(h[j:j+64])for j in range(0,len(idx),64)]).astype(float)
    b=DIR/'bridge_fixed/local';ref=np.load(b/'bridge.npz')['read']
    require(np.allclose(a[:,0],ref[idx,0],rtol=0,atol=1e-4),'readout')
    rows=[]
    for scope in ('primary','same'):
        ix=np.arange(len(tags)*8).reshape(-1,2,2,2)[tags==scope]
        for i in (0,1):
            for j in (0,1):
                ab=ix[:,i,j];x=idx[ab[:,0]];agg=group(m['family'][x],m['genus'][x])
                L=center(a[ab]);y=L[:,:,1]-L[:,:,0];e=sq(y).mean(1)
                for k in [1,2,3,4,5,7,8,11,12,13,14,20,21,23]:
                    w=L[:,:,k]-L[:,:,0]
                    row=dict(scope=scope,reg=i,order=j,arm=ARMS41[k])
                    ratios(row,agg,R=(e-sq(y-w).mean(1),e),power=(sq(w).mean(1),e))
                    rows.append(row)
    check41(d,'smooth.csv',rows,write);check41(d,'replay.csv',replay,write)
if __name__=='__main__':
    p=plan(dict(note='Read sensitivity for same native h40, native replay of K,V swaps at B28, K30/V30 when first head unchanged. Numerical control, no new intervention.'),['bridge','source','route','calibration'],['source','bridge_fixed'])
    cpu('calibration',p,run)
