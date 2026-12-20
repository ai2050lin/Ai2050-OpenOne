"""Re-express the static approximation in the original 8 KV blocks. FP64 parameter arithmetic, no model forward."""
from p4543_resume import *
from p4531_recover import arr31
SPEC=dict(scope='Algebraic check of static40, not evidence for a low-rank full block. FP64 local weights only. Compare factorization to explicit head sum on all unique changed token rows. Report singular spectrum of the effective linear term including pre-RMS weights, not residual or nonlinear MLP. Fixed 1010<-4458 first differing position, max predicted unit, audit gate/up preactivation contributions. Not a sufficient unit.',
 criterion='Require relative write error <1e-10 vs the same frozen coefficients evaluated uncollapsed, and gate/up identities <1e-8. Compare predicted top unit delta against actual saved FP32/BF16 forecast. No BF16 identity claim for regrouped products.')
def run(d,store):
    from safetensors import safe_open
    p=read(D/'replay/offline_plan.json');idx=read(MODEL/'model.safetensors.index.json')['weight_map'];seen=set()
    def get(key,j=None):
        name='model.layers.0.'+key+'.weight';shard=idx[name]
        if shard not in seen:
            require(sha(MODEL/shard)==p['snapshot']['hashes'][shard],shard);seen.add(shard)
        with safe_open(MODEL/shard,framework='pt',device='cpu')as f:
            w=f.get_tensor(name)
            if j is not None:w=w[j]
            return w.double().numpy()
    v=get('self_attn.v_proj');o=get('self_attn.o_proj');norm=get('input_layernorm')
    post=get('post_attention_layernorm');eps=read(MODEL/'config.json')['rms_norm_eps']
    cfg=np.load(D/'rank/local/fixed.npz');a=cfg['alpha'];b=cfg['beta'];C=o@b
    L=(o.reshape(5120,8,5,128)*a.reshape(1,8,5,1)).sum(2).reshape(5120,1024)
    R0=v*norm[None,:]
    print(now(),'weights and singular values',flush=True)
    left=np.linalg.qr(L,mode='r');right=np.linalg.qr(R0.T,mode='r')
    s=np.linalg.svd(left@right.T,compute_uv=False)
    u=np.cumsum(s*s)/sq(s)
    X,raw,ix,_,_,ids,end,diff,same,tok=layout42()
    z=np.load(D/'replay/local/units.npz')
    row=z['row'];pos=z['pos'];good=(row<2996)&diff[row,pos]
    sub=tok[row[good],pos[good]];q=meta()[1]
    keys=np.unique(sub);strings=[r['ids'][r['start']:r['pos'][0]+1] for r in q]
    flat=np.concatenate(strings);uniq,first=np.unique(flat,return_index=True)
    ptr=np.searchsorted(uniq,keys)
    require(np.array_equal(uniq[ptr],keys),'token rows')
    checked_states();folder=BASE/'p4531/capture/local'
    require(sha(folder/'span0.npy')==read(folder/'index.json')['files']['span0.npy'],'embedding spans')
    E=unpack(arr31('span0')[first[ptr]])
    normalize=lambda x:x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)
    Y=normalize(E)@R0.T
    full=(Y.reshape(-1,8,1,128)*a.reshape(1,8,5,1)).reshape(-1,5120)
    explicit=(full+b)@o.T
    collapsed=Y@L.T+C
    err=float(np.sqrt(sq(explicit-collapsed).sum()/sq(explicit).sum()))
    require(err<1.e-10,'operator')
    selected=np.flatnonzero((ids[row]==1010)&(ids[row^1]==4458)&good)
    datum=[];detail=[]
    for i in selected:
        rec,don=tok[row[i],pos[i]],tok[row[i]^1,pos[i]]
        ir,id_=np.searchsorted(keys,[rec,don]);embedding=E[id_]
        unit=int(z['picked'][i,0]);residual=embedding+C
        target=residual+L@Y[id_];pinned=residual+L@Y[ir]
        ws=[]
        for key in ('gate_proj','up_proj'):
            w=get('mlp.'+key,unit)*post
            ws.append(w)
            # Decompose delta before the post-attention RMS divisor and then its exact change.
            pooled=w@L;dy=Y[id_]-Y[ir]
            term=pooled*dy;scale=np.sqrt(np.mean(target**2)+eps);other=np.sqrt(np.mean(pinned**2)+eps)
            direct=term.sum()/scale;divisor=(w@pinned)*(1/scale-1/other)
            delta=w@(normalize(target)-normalize(pinned))
            via=((pooled@R0)*(normalize(embedding)-normalize(E[ir])))/scale
            require(abs(delta-direct-divisor)<1e-8 and abs(direct-via.sum())<1e-8,'terms')
            j=int(np.argmax(abs(via)));k=int(np.argmax(abs(term)))
            detail.append(dict(pos=int(pos[i]),unit=unit,part=key,direct=direct,denominator=divisor,total=delta,
                embeddingAxis=j,axisContribution=via[j],valueAxis=k,valueContribution=term[k]/scale))
        def gate(h):
            gate,up=np.stack(ws)@normalize(h)
            return gate,up,gate/(1+np.exp(-gate))*up
        g1,u1,z1=gate(target);g0,u0,z0=gate(pinned)
        datum.append(dict(pos=int(pos[i]),recipient=rec,donor=don,unit=unit,g0=g0,g1=g1,u0=u0,u1=u1,delta=z1-z0,
                        measuredForecast=float(z['predictTop'][i,0]),measuredTrue=float(z['onPred'][i,0])))
    for k,items in [('example',datum),('coordinates',detail)]:check41(d,k+'.csv',items,store)
    # Store only the effective left factor and offset. R0 reuses v_proj with input RMS weights.
    pack(d,'map.npz',dict(left=L.astype(np.float32),bias=C,singular=s,keys=keys),store)
    record=dict(unique=int(len(keys)),relative=err,n50=int(np.searchsorted(u,.5)+1),n90=int(np.searchsorted(u,.9)+1),
                n99=int(np.searchsorted(u,.99)+1),testedShards=sorted(seen))
    if store:save(d/'summary.json',record)
    else:require(read(d/'summary.json')==record,'operator verification')
    print(record,flush=True)
if __name__=='__main__':
    p=protocol('formula',SPEC,['formula'],['operator'])
    p['code']['p4531_recover.py']=sha(HERE/'p4531_recover.py')
    calc(p,run)
