"""Development only. Compare exact constraints under four permissions, no updates to a model."""
import p4466_run as b,p4466_address as a,p4466_measure as ev,p4466_native as nat
from p4466_run import BASE,HERE,src,u,k,need,np,read,save,file_sha,subjects,partitions
ROOT=BASE/'project'
PF=ROOT/'preflight.json'
D=ROOT/'local'
PARENT='85737ea9787c74dfce08633871afddccd09f1a1512b2f46af41083e374d30aba'
ARMS=['common','aliases','roster','all']
LIMIT=512
AIM=.075
RULE=('P4466 exploratory after seeing all failures. Keep eligible final rows at 1 for target '
 'or 0 otherwise, project worst allowed prefix to zero in the null space of those rows. '
 'Start from minimum norm, stop each direction once max allowed prefix <=.075 or 512 corrections. '
 'Compare Common (form0 common name, own other field, disjoint family guards form0), '
 'Aliases (both names form0 with same guards), Roster (all form0 prompts, including peers), '
 'All (entire set). Prefix constraints only on eligible prompts. No response from a held-out row '
 'to update keys. No new blind claim. Last two controls include otherwise forbidden peers. '
 'FP64 solve, FP32 maximum search, verify FP64 on all rows. Same fixed purple direction and '
 'BF16 merged check as native. Same >=.50 signed and <=.10 all positions relative gate. '
 'Report true target, sibling, unknown finals and novel prefix separately. '
 'Pairs pass only if both directions pass both continuous and merged screens. '
 'No new behavioral claims, no device model changes. CUDA>=8GiB free, '
 'host>=7GiB free, disk 3GiB, 1800s.')
def design():
    return b.make(__file__,[HERE/('p4466_'+x+'.py') for x in ['address','measure','capacity','native']],
        'P4466 固定末位响应后逐项抑制前缀，分离同组拟合与未拟合问法',
        '固定允许的末位写入后，向正交补投影能保留目标且压低前缀干扰，可能仍无法保护未见输入。',
        '四种暴露范围下等式最小范数起点，逐方向修正最差前缀。复核连续和合并后的全向量。',
        RULE,'project','All layers frozen. Fixed B34 linear product, no inference.',
        dict(parent_native=PARENT,arms=ARMS,limit=LIMIT,aim=AIM),True)
def prior():
    nat.prior();b.prior(nat)
    need(file_sha(nat.D/'index.json')==PARENT,'prior')
def plan(q,s,arm,ix):
    small=arm in ARMS[:2]
    pool=s['guards'] if small else range(2048)
    common=np.array([i for i in pool if arm=='all' or q['cases'][i]['form']==0])
    side=[];train=[];pres=[]
    for i in s['endpoints']:
        pos,neg=partitions(i,dict(common='one',aliases='two',roster='two',all='eight')[arm])
        extra=np.r_[pos,neg] if small else np.array([],int)
        ids=np.r_[common,extra]
        selected=ix[ids]
        side.append(extra);train.append(pos);pres.append(np.unique(selected[selected>=0]))
        need(set(pos)<=set(ids) and len(set(ids))==len(ids),'eligibility')
    return common,np.array(side),np.array(train),pres
def compute(q,s):
    import torch as t
    from torch.nn.functional import linear,pad
    log=a.loggers(D,1800)
    Z=a.inputs()
    ix=np.load(k.D/'prefix_map.npy')
    keys={};stats={};actions={}
    for arm_id,arm in enumerate(ARMS):
        pool,extra,fit,pres=plan(q,s,arm,ix)
        P=Z[pool].double()
        B=t.linalg.solve(P@P.T,P)
        def perpendicular(X):return X-(X@B.T)@P
        target=t.tensor(np.stack([np.isin(pool,pos) for pos in fit]),device='cuda',dtype=t.float64)
        address=target@B
        if extra.shape[1]:
            X=perpendicular(Z[extra].double())
            H=t.linalg.solve(X@X.transpose(1,2),X)
            address=H[:,:fit.shape[1]].sum(1)
        union=np.unique(np.concatenate(pres))
        A=Z[2048+union].float()
        allow=t.tensor(np.stack([np.isin(union,p) for p in pres]),device='cuda')
        trace=[];history=[]
        for loop in range(LIMIT+1):
            mag=(address.float()@A.T).abs_().masked_fill_(~allow,-1.)
            peak,idx=mag.max(1)
            ids=union[idx.cpu().numpy()]
            active=peak>AIM
            if loop%64==0 or not bool(active.any()):
                log(arm,arm_id*LIMIT+loop+1,4*LIMIT+190)
                history.append(dict(iter=loop,active=int(active.sum()),peak=float(peak.max())))
            if not bool(active.any()) or loop==LIMIT:break
            trace.append(np.where(active.cpu().numpy(),ids,-1))
            row=Z[2048+ids].double()
            R=perpendicular(row)
            if extra.shape[1]:
                coeff=(H@R.unsqueeze(2)).transpose(1,2)
                R=R-(coeff@X).squeeze(1)
            gain=(row*R).sum(1)
            need(bool((gain[active]>1e-12).all()),'degenerate')
            step=t.where(active,(row*address).sum(1)/gain,0.)
            address=address-step[:,None]*R
        keys[arm]=address.cpu().numpy()
        actions[arm]=np.array(trace,dtype=int).reshape(-1,46)
        stats[arm]=history
        del P,B,A
        if extra.shape[1]:del X,H
    save(D/'history.json',stats)
    np.savez(D/'actions.npz',**actions)
    np.savez(D/'keys.npz',**keys)
    mat=t.from_numpy(np.concatenate(list(keys.values()))).cuda()
    F=t.cat([mat@v.double().T for v in Z.split(4096)],1).cpu().numpy()
    np.savez(D/'responses.npz',**dict(zip(ARMS,np.split(F,4),strict=True)))
    W,delta,meta=nat.weights(q)
    need(meta['ids']==read(nat.D/'conditions.json')['ids'] and np.array_equal(delta.cpu().numpy(),
         np.load(nat.D/'direction.npy')),'same direction')
    n=len(Z)
    Z=pad(Z,(0,0,0,(-n)%512))
    def product(matrix):return t.cat([linear(v,matrix) for v in Z.split(512)])
    original=product(W)
    post=t.from_numpy(u.source('B34','post')).view(t.bfloat16).cuda()
    need(np.array_equal((post+original[:2048]).view(t.uint16).cpu().numpy(),u.state(35)[:,1]),'base')
    scale=delta.norm()
    unit=delta/scale
    base=W.float()
    values=[]
    for i,row in enumerate(mat.float()):
        M=t.addr(base,delta,row).bfloat16()
        diff=product(M).float().sub_(original)
        values.append(t.stack([diff@unit,diff.norm(dim=1)],1)[:n]/scale)
        if i%20==0:log('merge',4*LIMIT+i+1,4*LIMIT+190)
    np.savez(D/'merged.npz',**dict(zip(ARMS,np.split(t.stack(values).cpu().numpy(),4),strict=True)))
    log('done',4*LIMIT+190,4*LIMIT+190)
def score(q,s,first):
    ix=np.load(k.D/'prefix_map.npy')
    table=[];groups=[]
    allnames=['keys','actions','responses','merged']
    data=[dict(np.load(D/(name+'.npz'))) for name in allnames]
    for arm,name in zip(ARMS,['one_path','two_path','two_path','exposed_all'],strict=True):
        A,T,F,Y=[v[arm] for v in data]
        need(np.isfinite(Y).all() and np.isfinite(F).all(),'finite')
        pool,extra,fit,pres=plan(q,s,arm,ix)
        mask=[]
        for variant,V,M in [('raw',F,np.abs(F)),('merge',Y[:,:,0].astype(float),Y[:,:,1].astype(float))]:
            rows,g=ev.panel(q,s,name,V,M,ix,np.linalg.norm(A,axis=1))
            for i,r in enumerate(rows):
                train=np.r_[pool,extra[i]]
                neg=np.setdiff1d(train,fit[i])
                steps=T[:,i][T[:,i]>=0]
                need(set(steps)<=set(pres[i]),'foreign action')
                tp=float(M[i,2048+pres[i]].max())
                tf=float(M[i,neg].max())
                low=float(V[i,fit[i]].min())
                if variant=='raw':
                    need(np.max(abs(V[i,fit[i]]-1))<1e-6 and tf<1e-6,'fixed')
                    if len(steps)<LIMIT:need(tp<=AIM+1e-5,'converged')
                r.update(label=arm+'_'+variant,train_max=max(tp,tf),fit_min=low,train_pre=tp,train_end=tf,
                         fit_pass=low>=.50 and max(tp,tf)<=.1*low,iterations=len(steps),allowed_prefix=len(pres[i]))
            g.update(label=arm+'_'+variant,max_train_pre=max(r['train_pre'] for r in rows),
                      train_max=float(np.median([r['train_max'] for r in rows])),
                      worst_steps=max(r['iterations'] for r in rows),median_steps=float(np.median([r['iterations'] for r in rows])))
            for col in ['fit_pass','pass_all']:
                yes=np.array([x[col] for x in rows])
                g[col]=int(yes.sum());g[col+'_pairs']=int(yes.reshape(-1,2).all(1).sum())
            mask.append(yes)
            both=mask[0]&mask[-1]
            g.update(joint=int(both.sum()),joint_pairs=int(both.reshape(-1,2).all(1).sum()))
            table+=rows;groups.append(g)
    return dict(scope='Development and exposed diagnostic only. Joint counts read on merged rows.',groups=groups),table,groups
if __name__=='__main__':b.execute(src.arguments(),ROOT,design,compute,score,prior,True,3)
