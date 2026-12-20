"""P4497. Freeze B11 unit sets and predictions before native intervention."""
from p4497_base import *
from unittest.mock import patch
import p4497_precision as pc,p4497_pool as pl
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='1de2ce014779f6e25800310fb5f847cb4f8220f15e47b75c13c679c90aa16b41'
POOL='822e7f0c084a216fa2b286e9e19383a6bd58dcba9eb254d46cbc5e9f17bad593'
K=1024;U=7112;W=17408
TEST=['joint','one','near','dynamic','matched','shared','linear','gate','up','freeze','rescue','sham']
MASK=['noW','noV','noAtt']
KEYS=TEST+MASK+['sparse']+['s'+k for k in MASK]
idx=KEYS.index
ARMS=[ft.arm(k,'RAM') for k in KEYS]
def prior():
    prior97();checkmod(pc,PAR);checkmod(pl,POOL)
def design():
    plan,q,s=plan97(__file__,'forecast','逐词片预选 B11 真实门乘积并冻结干预预报',
       '逐词片按二阶项选择的 B11 单元会比同数目、相近自然激活和列长的对照更能影响上游颜色读取，且干预效应可预报。',
       '给定自然前缀和外源写入，以有限增量算出选择量。先保存名单、固定与补回预报。另复用四格实测分离门近似误差。',
       'Known families, no new-family claim, failed P4497 material floor. Qwen3-14B. P4495 minus. '
       'Natural BF16 states and FP32 finite increments B6..29 only. Dense finite as computational '
       'reference. Predict clamp effects B11 name span. Natural product replacing perturbed product '
       'for card-frequency 7112 and log-activation and column length nearest unit per token. Top1024 '
       'by absolute second-order term vs top linear, card frequency or random disjoint matched by 8x8 '
       'rank strata on clean absolute product and down column norm. Log mismatch; require >=.95 in '
       'same strata overall and <=.10 pooled absolute standardized mean difference in each logged '
       'variable, else matched comparison inconclusive. Freeze only gate or up for dynamic set. '
       'Freeze whole B11 product, then restore perturbed values only on dynamic or matched set. '
       'B11 clean inputs before name-end only, no color label, answer, post-intervention measurements '
       'or part input for selection. Verify previous dense and sparse unclamped V relative <.001. '
       'Additionally QK x V four-cell interaction with dense and sparse (1024 corrections per layer) '
       'vs quadratic: R>.30 gain>=.10 lower>0 on V and native at both forms singles and crossed. '
       'Assess tail32 too. Family4000 seed4475. CPU scoring. CUDA 2700s 72MiB.',
       dict(precision=PAR,pool=POOL,arms=ARMS,K=K,unit=U,matching_seed=4497),['p4497_precision.py','p4497_pool.py'],True)
    plan['acquisition']['capture'].update(targets=['B11/U7112','B28/H6','B30/H5'],layers=list(range(31)))
    validate_plan(plan);return plan,q,s
def fixed():
    count=np.load(pr.D/'count.npy')[11-6,0]
    ids=np.argsort(-count,kind='stable')[:K]
    need(ids[0]==U,'card rank')
    return ids
def bins(x):return np.argsort(np.argsort(x,kind='stable'),kind='stable')*8//W
def matches(x,w,wb,sel,rng):
    # Sample without replacement in each stratum; if exhausted record the number filled outside.
    codes=8*bins(x)+wb
    avail=np.ones(W,dtype=bool);avail[sel]=False
    order=rng.permutation(W)
    order=order[avail[order]]
    order=order[np.argsort(codes[order],kind='stable')]
    freq=np.bincount(codes[sel],minlength=64);sizes=np.bincount(codes[order],minlength=64)
    keep=np.arange(len(order))<np.repeat(sizes.cumsum()-sizes+freq,sizes)
    good=order[keep]
    fill=K-len(good)
    ctrl=np.r_[good,rng.choice(order[~keep],size=fill,replace=False)] if fill else good
    f=np.log(np.maximum(1.e-8,x))
    dist=(f-f[U])**2+(w-w[U])**2
    dist[U]=np.inf
    near=dist.argmin()
    need(np.all(avail[ctrl]) and len(np.unique(ctrl))==K and near!=U,'disjoint')
    # Sum, sum of squares and N for exact aggregate checks.
    stats=[len(good),abs(w[U]-w[near]),abs(f[U]-f[near])]
    for v in [f,w]:
        for ix in [sel,ctrl]:
            a=v[ix].astype(float);stats.extend([a.sum(),a@a])
    return near,ctrl,stats
def groups(t,layer,l,g,u,dg,du,meta):
    size=g.shape[:2]
    v=g[:,:,0];w=u[:,:,0];dg=dg[:,:,0];du=du[:,:,0]
    sig=v.sigmoid();grad=sig*(1+v*(1-sig))
    a=(v*sig*w).abs()
    second=grad*dg*du+.5*sig*(1-sig)*(2+v*(1-2*sig))*w*dg.square()
    linear=grad*w*dg+v*sig*du
    def top(x):return x.abs().topk(K,dim=-1,sorted=False).indices
    if 'weight' not in meta:
        weight=layer.mlp.down_proj.weight.norm(dim=0).cpu().numpy().astype(float)
        meta.update(weight=np.log(weight),wb=bins(weight))
    take=top(second).cpu().numpy();first=top(linear).cpu().numpy()
    vals=a.cpu().numpy()
    order=meta['groups'][meta['step']];meta['step']+=1
    other=np.zeros_like(take);near=np.zeros((*size,1),dtype=int)
    for i,item in enumerate(order):
        for j in range(meta['sizes'][item]):
            k=meta['offset'][item]+j
            near[i,j,0],other[i,j],meta['stats'][k]=matches(vals[i,j],meta['weight'],meta['wb'],take[i,j],meta['rng'])
            meta['ids'][k]=np.r_[near[i,j],take[i,j],other[i,j],first[i,j]]
    def ids(x):return t.as_tensor(x,device='cuda').expand(*size,-1)
    return dict(one=ids([U]),near=ids(near),dynamic=ids(take),linear=ids(first),matched=ids(other),shared=ids(meta['fixed']))
def gate(t,l,layer,g,u,dg,du,flags,meta):
    h=layer.mlp.act_fn(g);natural=h*u
    v=layer.mlp.act_fn(g+dg)
    delta=v*(u+du)-natural
    j=idx('sparse');sg=dg[:,:,j:];su=du[:,:,j:]
    p=g.sigmoid();grad=p*(1+g*(1-p))
    linear=grad*u*sg+h*su
    second=grad*sg*su+.5*p*(1-p)*(2+g*(1-2*p))*u*sg.square()
    keep=second.abs().topk(K,dim=-1,sorted=False).indices
    delta[:,:,j:]=linear.scatter(-1,keep,delta[:,:,j:].gather(-1,keep))
    if l==11:
        chosen=groups(t,layer,l,g,u,dg,du,meta)
        for key,ids in chosen.items():delta[:,:,idx(key)].scatter_(2,ids,0.)
        for key in ['freeze','rescue','sham']:
            z=delta[:,:,idx(key)]
            if key=='freeze':z.zero_()
            else:
                keep=chosen['dynamic' if key=='rescue' else 'matched']
                live=z.gather(2,keep)
                z.zero_().scatter_(2,keep,live)
        for key in ['gate','up']:
            i=idx(key);z=delta[:,:,i]
            keep=chosen['dynamic']
            alt=h[:,:,0]*du[:,:,i] if key=='gate' else (v[:,:,i]-h[:,:,0])*u[:,:,0]
            z.scatter_(2,keep,alt.gather(2,keep))
    return delta
@threadpool_limits.wrap(limits=3)
def run(q,s):
    sizes=panel(q)[1];n=sizes.sum()
    order=[]
    for j in (0,340):
        seq=np.argsort(sizes[j:j+340],kind='stable')+j
        order.extend([seq[u:u+12] for u in range(0,340,12)])
    meta=dict(groups=order,step=0,sizes=sizes,offset=sizes.cumsum()-sizes,fixed=fixed(),
         ids=np.zeros((n,3*K+1),np.uint16),stats=np.full((n,11),np.nan),rng=np.random.default_rng(4497),allow={})
    with patch.object(stage,'advance',pr.advance),patch.object(pr,'KEYS',TEST+MASK+['sparse']+MASK):
        stage.collect(D,q,ARMS,gate,meta)
    need(meta['step']==len(order) and np.isfinite(meta['stats']).all(),'all tokens')
    np.savez(D/'units.npz',ids=meta['ids'],stats=meta['stats'],fixed=meta['fixed'],sizes=sizes,lognorm=meta['weight'])
def balance(stats):
    n=len(stats)*K
    share=float(stats[:,0].sum()/n)
    gap=[]
    for j in [3,7]:
        x=stats[:,j:j+4].sum(0)/n
        gap.append(float((x[0]-x[2])/np.sqrt(.5*(x[1]-x[0]**2+x[3]-x[2]**2))))
    return dict(n=len(stats),fraction=share,gaps=gap,near=stats[:,1:3].mean(0).tolist(),
           passed=bool(share>=.95 and max(map(abs,gap))<=.10))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    with np.load(D/'units.npz') as z:
        stats=z['stats']
        need(np.array_equal(z['sizes'],panel(q)[1]) and np.array_equal(z['fixed'],fixed()),'roster')
        ids=z['ids'];need(len(ids)==panel(q)[1].sum() and ids.max()<W,'token sets')
    x=np.load(D/'estimate.npy').astype(float)
    prev=np.load(pr.D/'estimate.npy').astype(float)
    need(not read(D/'source.json')['invalid'],'finite')
    errs=[rel(x[:,idx(i)],prev[:,pr.idx(k)]) for i,k in [('joint','joint'),('sparse','second1024')]]
    need(max(errs)<.001,'parity '+str(errs))
    result=dict(replication=errs,balance=balance(stats));tab=[];out=[]
    a,bv,c,co=pc.source();J=ft.fixedJ();f=fam(q)
    def interaction(name,key):
        return x[:,idx(name)]-x[:,idx(key+'noV')]-x[:,idx(key+'noW')]+x[:,idx(key+'noAtt')]
    quad=fc.interact(a,'weight_value')[1]
    for name,key in [('joint',''),('sparse','s')]:
        est=interaction(name,key);res=result[name]={}
        for mode,val in [('V',bv),('native',co['native']),('tail32',co['tail32'])]:
            truth=fc.interact(val,'weight_value')[1]
            y,z=(est,quad) if mode=='V' else (J(est),J(quad))
            r=res[mode]=measure(truth,y,z,f)
            for fr,forms in r.items():
                for metric,v in forms.items():
                    out.append(dict(arm=name,mode=mode,frame=fr,metric=metric,R=v['R'][0],lower=v['R'][1],
                         quad=v['simple'][0],gain=v['gain'][0],low=v['gain'][1],
                         win=bool(v['R'][0]>.30 and v['gain'][0]>=.10 and v['gain'][1]>0)))
    for i,v in enumerate(crosscheck(q)):
        tab.append(dict(case=v['case_id'],**{key:float(np.linalg.norm(x[i,idx(key)]-x[i,0])) for key in TEST[1:]}))
    return result,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
