"""Fixed preselected representations, pooled by causal name spans. No gallery labels here."""
from p4520_account import *
F20=BASE20/'features'
LAND20=(0,5,12,20,27,29)
def raw20(m,p,l):
    return B17(np.concatenate([old20(m,p,l),np.load(D20/f'hs{l}.npy')]))
def features20(q,log):
    from safetensors import safe_open
    from scipy.sparse import csr_matrix
    m,p,h,tr,te=addresses19()
    addr=np.load(E20/'local/panel.npz')['addr'];loc,valid,ids=slots20(addr)
    a,b0=np.where(addr>=0)
    weights=1/valid.sum(1)
    pool=csr_matrix((weights[a],(a,addr[a,b0])),shape=(len(p),13000))
    F={};rows=[]
    pr=np.load(D20/'projections.npz');raw=pr['raw'];mid=pr['mid']
    invs=np.load(X20/'local/panel.npz')['inverses']
    folder=grid.parent.MDL;ix=read(folder/'model.safetensors.index.json')['weight_map']
    vkey='model.layers.29.self_attn.v_proj.weight';scale='model.layers.29.input_layernorm.weight'
    path=ix[vkey]
    need(ix[scale]==path and file_sha(folder/path)==q['snapshot']['hashes'][path],'V')
    with safe_open(str(folder/path),framework='pt',device='cpu')as f:
        W=f.get_tensor(vkey).float().numpy().astype(float).reshape(8,128,-1)
        W*=f.get_tensor(scale).float().numpy().astype(float)
    norms=np.linalg.norm(W,axis=(1,2))
    alt=min([j for j in range(8) if j!=2],key=lambda j:abs(norms[j]-norms[2]))
    unit=W[alt]*(norms[2]/norms[alt])
    probe=np.random.default_rng(4520).standard_normal((128,5120));probe*=norms[2]/np.linalg.norm(probe)
    V=B17(np.load(D19/'gqa.npz')['v'])
    expected=np.zeros((len(p),128),float)
    np.add.at(expected,a,V[a,b0]*weights[a,None])
    F['nativeV']=expected
    F['finalV']=V[np.arange(len(p)),[r['pos'][0]for r in p]]
    for k,l in enumerate(LAND20):
        x=raw20(m,p,l);s=invs[l,:,None]
        if l==0:F['embedding']=pool@x
        z=pool@(x*s)
        F['hs'+str(l)]=z
        F['V'+str(l)]=pool@(raw[l]*s)
        if l==29:
            F['otherV']=z@unit.T;F['randomV']=z@probe.T
            F['suffix']=x[:len(p)]*s[:len(p)]
            F['inputFinalScale']=pool@(raw[0]*s)
            F['context']=pool@((raw[-1]-raw[0])*s)
            att=np.sum(mid.astype(float)-raw[:-1],axis=0)
            F['att']=pool@(att*s);F['mlp']=pool@((raw[-1].astype(float)-raw[0]-att)*s)
        rows.append(dict(boundary=l,meanLength=float(valid.sum(1).mean()),relative=float(np.linalg.norm(F['V'+str(l)]-z@W[2].T)/np.linalg.norm(F['V'+str(l)]))))
        log('pool'+str(l),k+1,7)
    for root in [DG,OD,RD,D16]:files15(root,['hs27.npy'])
    F['query27']=raw17(m,np.array([r['j']for r in p]),27)
    error=float(np.linalg.norm(F['nativeV']-F['V29'])/np.linalg.norm(F['nativeV']))
    need(max(r['relative']for r in rows)<1.e-5 and error<.01,'pre-O weights')
    need(abs(F['V29']-F['inputFinalScale']-F['att']-F['mlp']).max()<1.e-6,'layers')
    summary=[dict(feature=tag,dimensions=x.shape[1],meanNorm=float(np.linalg.norm(x,axis=1).mean()))for tag,x in F.items()]
    archive20(F20,**{k:x.astype(np.float32)for k,x in F.items()})
    return dict(alt=alt,norms=norms.tolist(),native=error,order=list(F)),rows,summary
if __name__=='__main__':
    stage20(F20,features20,dict(common=SPEC20,rep='RMS-normalize each name position in its own layer, no learned gamma for unprojected hs, average over span. Compare static embedding, mean hs0/5/12/20/27/29, final name, query27, V at fixed depth, matched real same-norm group and Gaussian. Focus hs29 pooled and native group V. Pre-B29 projections use B29 weights diagnostically. Reuse pool features for retrieval and color. Relative error <1e-5 for effective projections. Native V discrepancy <.01.'),[G20,E20,X20],['p4520_account.py'])
