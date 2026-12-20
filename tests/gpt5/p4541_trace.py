"""Re-use P4531 name-end residuals to locate when identical last tokens diverge on the native V maps."""
from p4541_route import *
LEVELS=[0,4,8,12,16,20,24,26,27,28,29,30]
SPEC=dict(boundary=LEVELS,scope='Retrospective readout. Use name-end only. Identical token strata. Fixed projection by actual RMS and V rows (same KV group #1, different layers). Results compare identical rep lengths. Natural RMS read at checkpoints vs actual V; telescope projections with fixed final RMS as separate accounting. All rows and matching last ID only. Do not equate direct skip accounting with interventions.',
      causal='Reuse arm tailV and restV, sameTokenV, changedV: direct removal of confound by matching token ID at last position. Report output fidelity vs all name V. No absolute rank claims. Same-vs-different name effects judged on signs and error, not single aliases.')
def weights(l):
    from safetensors import safe_open
    lookup=read(MODEL/'model.safetensors.index.json')['weight_map']
    def get(key):
        with safe_open(MODEL/lookup[key],framework='pt',device='cpu') as f:
            w=f.get_tensor(key)
            if w.ndim==2:w=w[128:256]
            return w.float().numpy()
    nm='model.layers.'+str(l)
    return get(nm+'.input_layernorm.weight')[:,None]*get(nm+'.self_attn.v_proj.weight').T
def checked_states():
    p=BASE/'p4531/capture/local'
    receipt=read(source(4531,'recovered','conclusion.json'))['receipt']
    require(sha(p/'index.json')==receipt,'states')
    return read(p/'replay.json')['states']
def run(d,write):
    X=fields('eval');r=X['meta'];root=DIR/sys.argv[1]/'local'
    idx,tags,z,v=measured(X,root);order=np.arange(len(tags)*8).reshape(-1,2,2,2)
    _,u,j,_,st,en,tokens=layout(X)
    ids=r['qid'][u];native=checked_states();src=np.load(source(4531,'material','panel.npz'))['origin']
    eps=read(MODEL/'config.json')['rms_norm_eps']
    n=len(u);rows=[];result=[];last=tokens[u,en[u]]
    K={l:weights(l)for l in HEAD}
    rep=np.unique(j,return_index=True)[1];require(np.array_equal(idx[rep],u),'axes')
    actual={l:unpack(z['qkv'+str(l)][rep,en[u]+65]) for l in HEAD}
    h={};mag={}
    for k in LEVELS:
        raw=engine.fetch30(src,k);require(hashlib.sha256(raw.tobytes()).hexdigest()==native[k],'h'+str(k))
        x=unpack(raw[ids,0]).astype(np.float32);del raw
        if k==0:
            # A token has one embedding. Verify raw equality, project its row once,
            # and gather the results to avoid FP32 GEMM partition roundoff for duplicates.
            _,first,inv=np.unique(last,return_index=True,return_inverse=True)
            require(np.array_equal(x,x[first[inv]]),'nonidentical static token rows')
            x=x[first]
        mag[k]=np.sqrt((x*x).mean(1,keepdims=True)+eps)
        if k==0:mag[k]=mag[k][inv]
        for l in HEAD:
            if k<=l:
                arr=(x@K[l]).astype(float)
                h[k,l]=arr[inv]if k==0 else arr
        if k%4==0:print(now(),'verified hs',k,flush=True)
    for l in HEAD:
        rel=np.linalg.norm(h[l,l]/mag[l]-actual[l])/np.linalg.norm(actual[l])
        print('absolute V reconstruction',l,rel,flush=True)
        require(rel<.01,'reconstruction')
    L=center(v[:,:,:11]);delta=L-L[:,:1]
    for scope in ('primary','same'):
        for reg in [0,1]:
            for q in [0,1]:
                full=order[tags==scope,reg,q];A,B=j[full].T
                for sub,keep in [('all',np.ones(len(A),bool)),('equal',last[A]==last[B])]:
                    loc=full[keep];a,b=j[loc].T;fname=r['family'][u[a]];g=r['genus'][u[a]]
                    agg=group(fname,g)
                    rec=dict(scope=scope,reg=reg,order=q,subset=sub,n=len(loc),genus=len(set(g)),families=len(set(fname)))
                    target=delta[loc,3];T=sq(target).mean(1)
                    for arm in [7,8,20,21]:
                        y=delta[loc,arm];row=dict(**rec,arm=ARMS41[arm])
                        ratios(row,agg,R=(T-sq(target-y).mean(1),T),P=(dot(y,target).mean(1),T),energy=(sq(y).mean(1),T))
                        row['changed']=int((win(L[loc,arm])!=win(L[loc,0])).sum());result.append(row)
                    for l in HEAD:
                        W=actual[l];truth=W[a]-W[b];den=sq(truth)
                        prev=np.zeros_like(truth)
                        for k in LEVELS:
                            if k>l:continue
                            proj=h[k,l]/mag[k];item=proj[a]-proj[b]
                            fixed=h[k,l]/mag[l];subtotal=fixed[a]-fixed[b]
                            if sub=='equal'and k==0:require(np.array_equal(proj[a],proj[b]),'same row')
                            row=dict(**rec,L=l,k=k)
                            ratios(row,agg,R=(den-sq(truth-item),den),contrib=(dot(subtotal-prev,truth),den),
                                cumulative=(dot(subtotal,truth),den),energy=(sq(item),den))
                            prev=subtotal;rows.append(row)
    for nm,records in [('read',rows),('strata',result)]:check41(d,nm+'.csv',records,write)
if __name__=='__main__':
    p=plan(SPEC,['bridge','source','route','trace'],[sys.argv[1]])
    p.update(states=checked_states(),recovered=sha(source(4531,'recovered','conclusion.json')))
    cpu(sys.argv[2],p,run)
