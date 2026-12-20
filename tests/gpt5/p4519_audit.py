"""P4519 offline checks and independent reductions. No new forward pass."""
from p4519_scale import *
from p4519_shared import S19,T19
def audit19():
    from safetensors import safe_open
    q=prior19();path=BASE19/'audit.json'
    roots=[G19,L19,J19,A19,T19,V19,S19,C19,P19,U19]
    stages={r.name:check19(r)for r in roots}
    for r in roots:
        spec=read(r/'offline_plan.json')
        need(spec['snapshot']==q['snapshot'] and all(stages[k]==v for k,v in spec['inputs'].items()),r.name)
    old=BASE19/'transfer';attempt=read(old/'local/index.json')
    need(attempt['state']=='failed'and 'IndexError: too many indices' in attempt['error'] and attempt['files']==src.inventory(old/'local'),'failure')
    need(file_sha(old/'offline_plan.json')==attempt['plan'] and all(file_sha(HERE/k)==v for k,v in read(old/'offline_plan.json')['code'].items()),'old')
    before=(HERE/'p4519_transfer.py').read_text('utf8')
    need(before.replace('den=sq(response(total))','den=response(total)**2').replace('def transfer19(',"T19=BASE19/'transfer_fixed'\ndef transfer19(")==(HERE/'p4519_transfer_fixed.py').read_text('utf8'),'repair')
    m,p,h,tr,te=addresses19()
    need(set(m['a'][j]['family']for j in te).isdisjoint({m['a'][j]['family']for j in tr}),'split')
    need(read(D19/'index.json')['end']<=read(J19/'local/index.json')['start'],'serial')
    for r in [G19,J19]:
        meta=read(r/'local/runtime.json')
        need(meta['plan']==file_sha(r/'offline_plan.json') and meta['offline']and meta['runtime']==b.runtime_identity(),'runtime')
    # Independent loop with causal trimming rather than padded batched multiplication.
    g=np.load(D19/'gqa.npz')
    Q,K,V=[B17(g[k]).astype(float)for k in ('q','k','v')]
    a=np.load(A19/'local/panel.npz')
    w=a['weights'];obs=a['components'].sum(2)
    err=0.;avg=[]
    for j,z in enumerate(p):
        end=len(z['ids']);s=Q[j]@K[j,:end].T/np.sqrt(128)
        ex=np.exp(s-s.max(1,keepdims=True));prob=ex/ex.sum(1,keepdims=True)
        err=max(err,float(abs(prob-w[j,:,:end]).max()),float(abs(prob@V[j,:end]-obs[j]).max()))
        avg.append(V[j,z['spans']['N']].mean(0))
    need(err<1.e-9,'causal sum')
    # Closed form RMS term versus GPU VJP projected back into the two-head input.
    folder=grid.parent.MDL;key='model.layers.29.self_attn.o_proj.weight'
    file=read(folder/'model.safetensors.index.json')['weight_map'][key]
    need(file_sha(folder/file)==q['snapshot']['hashes'][file],'weights')
    with safe_open(str(folder/file),framework='pt',device='cpu')as src0:
        mat=src0.get_tensor(key)[:,np.r_[1792:1920,1280:1408].tolist()].float().numpy().astype(float)
    W=load17(q)[0][1,:2];x=B17(np.load(D17/'b34.npz')['mid'][h.ravel()]).astype(float)
    r=(np.mean(x*x,1)+read(D17/'header.json')['eps'])**-.5
    derivative=(W@mat)[None]*r[:,None,None]-(x@W.T)[:,:,None]*(x@mat)[:,None,:]*r[:,None,None]**3/5120
    j0=np.load(J19/'local/partial.npz')
    delta=float(np.linalg.norm(derivative-j0['norm34'])/np.linalg.norm(derivative))
    need(delta<1e-5,'normalization')
    # Directly recalibrate across folds for the mean sensitivity prediction.
    half=act18(29)[0][h][:,:,:,[14,10]].reshape(*h.shape,-1).astype(float)
    op=np.load(S19/'local/panel.npz')['globalMean']
    proj=half@op.T
    actual=np.load(TR17/'local/projection.npz')['measured'][h][:,:,:,1,:2].astype(float)
    families=bygen17(m,te);a0=[];b0=[]
    for group,ids in families:
        left,right=np.array(list(itertools.combinations(ids,2))).T
        px=proj[left,0]-proj[right,0];ty=actual[left,0,::-1]-actual[right,0,::-1]
        a0.append(px.ravel()/np.sqrt(px.size));b0.append(ty.ravel()/np.sqrt(ty.size))
    loss=0.
    for i,((f,_),ids)in enumerate(families):
        choose=[j for j,(k,_)in enumerate(families)if k[0]!=f]
        l=np.concatenate([a0[j]for j in choose]);t=np.concatenate([b0[j]for j in choose])
        beta=max(0.,(l@t)/(l@l));loss+=np.sum((b0[i]-beta*a0[i])**2)
    R=1-loss/sum(y@y for y in b0)
    need(abs(R-float(readcsv16(S19)[0]['R']))<1.e-9,'prediction')
    # Check combined retrieval by direct sums of squared distances.
    states=raw17(m,np.array([r['j']for r in p]),27)[h].astype(float)
    def unit(x):
        a=x[te]-x[tr].mean(0)
        return a/np.linalg.norm(a,axis=-1,keepdims=True)
    u=np.concatenate([unit(states),unit(np.array(avg)[h])],-1)
    from scipy.spatial.distance import cdist
    hit=np.ones(len(te),bool);all_scores=[]
    for s in [0,1]:
        for d in [0,1]:
            y=cdist(u[:,s,d],u[:,1-s,1-d],metric='sqeuclidean')
            hit&=(y.argmin(1)==np.arange(len(te)))
    need(np.array_equal(hit,np.load(C19/'local/panel.npz')['both'][:,4]),'retrieval')
    for d in range(2):
        distances=cdist(u[:,0,d],u.reshape(-1,u.shape[-1]),metric='sqeuclidean')
        all_scores.append((1-distances*.25).reshape(len(te),len(te),2,2))
    sim=np.stack(all_scores,1)
    vals=readcsv16(U19);worst=0.
    for i,j in enumerate(te):
        for role in range(2):
            v=vals[i+role*len(te)]
            t=sim[i,:,:,role,:];own=t[:,i].min();neg=np.delete(t,i,axis=1).max()
            need(v['taxon']==m['a'][j]['taxon'],'taxon')
            worst=max(worst,abs(float(v['ownMin'])-own),abs(float(v['wrongMax'])-neg))
    need(worst<1.e-9,'scores')
    checks=dict(rows=len(p),primary=int(h.size),replayMax=err,rmsRelative=delta,sharedR=R,BothNames=int(hit.sum()),scoreError=float(worst))
    data=dict(phase=4519,scope=MODE15,receipt=None,parent=P18HASH,stages=stages,failedTransfer=file_sha(old/'local/index.json'),
        code={v.name:file_sha(v)for v in sorted(HERE.glob('p4519_*.py'))},checks=checks,
        limits='Local rechecks on known materials only. Derivatives are not finite interventions. No evidence of persistent edits. Secondary decompositions, rankings and cutoff diagnostics are exploratory.')
    if not path.exists():save(path,data)
    need(read(path)==data,'audit drift')
    print(parent.now(),file_sha(path),checks)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit19()
