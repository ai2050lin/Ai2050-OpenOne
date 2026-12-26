from p4616_base import *
from scipy.optimize import linear_sum_assignment
def split():
    tr=np.load(T/'trace1/trace.npz')
    g=read(T/'groups.json');out={}
    # discovery pairs x prompt x form x plant x unit
    for j in range(8,14):
        a=tr[str(j)].astype(float)
        v=a[:,0,g[str(j)]['candidate']]/a[:,1].sum(1,keepdims=True)
        x=v.reshape(2,32,2,2,-1)[:,:12].transpose(1,0,2,3,4)
        sign=np.array([1,-1])
        fac=np.stack([(x*w).mean((1,2,3))for w in [1,sign[None,:,None,None],sign[None,None,:,None],sign[:,None,None,None]]])
        share=(fac**2).mean(1)/(x**2).mean((0,1,2,3))
        _,order=linear_sum_assignment(-np.repeat(share,32,axis=0))
        order=order.reshape(4,32)
        out[str(j)]=dict(groups=np.array(g[str(j)]['candidate'])[order].tolist(),share=share.tolist(),order=order.tolist(),average=share[:,order].mean(-1).tolist())
    write(Z/'parts.json',out)
def cross(K):
    # [pair, source question, receiver template, receiver form]
    u=(K[:,0]+K[:,6])/2
    return (u[:,[1,4,12,13]]-u[:,[7,10,14,15]]).reshape(-1,2,2)/2
def predict():
    from safetensors import safe_open
    idx=read(Q/'model.safetensors.index.json')['weight_map']
    key='model.embed_tokens.weight'
    rr=orig['rows'];tokens=[r['ids'][r['start']:r['end']]for i,r in enumerate(rr)if i%16 in [0,3,6,9]]
    with safe_open(Q/idx[key],framework='pt',device='cpu')as f:
        w=f.get_tensor(key)
        feats=np.stack([np.stack([v[0],v[-1],v.mean(0)])for v in [w[z].float().numpy()for z in tokens]])
    assert abs(feats[:,2]-np.load(A/'grad1/local/name0.npy')).max()<1e-5
    def sim(x):
        n=x.astype(float);n/=np.linalg.norm(n,axis=1,keepdims=True)
        return n@n.T
    vocab=sorted(set(sum(tokens,[])))
    lex=sim(np.array([[z.count(u)for u in vocab]for z in tokens]))
    size=np.array(list(map(len,tokens)))
    length=np.exp(-(size[:,None]-size[None,:])**2/4)
    embed=sum(sim(x)for x in feats.transpose(1,0,2))/3
    kernels=[length,(lex+length)/2,embed,(lex+length+embed)/3]
    K=np.load(A/'grad1/local/kernel.npy').astype(float)
    assert K.shape==(101,16,16)
    Y=cross(K)
    pred=np.zeros((5,101,2,2))
    for j,base in enumerate(kernels,1):
        def key(form,op):
            v=base[form::2,form::2].reshape(101,2,101,2)
            return (v[:,0,:,0]+v[:,1,:,1]+op*(v[:,0,:,1]+v[:,1,:,0]))/2
        for b in range(2):
            H=key(b,-1)*(1+key(0,1))/3
            for f in range(4):
                te=families%4==f;tr=~te
                pred[j,te,:,b]=H[te][:,tr]@np.linalg.solve(H[tr][:,tr]+.1*np.eye(tr.sum()),Y[tr,:,b])
    np.savez(Z/'pred.npz',prediction=pred,old=Y,fold=families%4,features=feats,methods=['zero','length','word','embedding','joint'])
if __name__=='__main__':
    check_write(Z,1<<27);assert not (Z/'lock.json').exists()
    assert read(Z/'seal.json')
    split();predict()
    write(Z/'lock.json',dict(time=time.strftime('%F %T'),order=['common','form','plant','question'],files={f.relative_to(ROOT).as_posix():sha(f) for f in [Z/k for k in ['pred.npz','parts.json','seal.json','rows.json']]+[Path(__file__)]}))
    print('locked',len(test))
