"""Two-way P4467 exchange gives four cells with prefix fixed or last vector fixed."""
from threadpoolctl import threadpool_limits
import json,p4467_swap as sw,p4467_trace as tr,p4467_shared as sh
from p4467_shared import BASE,HERE,b,nat,need,save,file_sha,read,src,execute,np,f64
ROOT=BASE/'cube';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='af475d6e1bd19a845d522cc6093e0557dbf381a56410f98515c0a1802907d057'
RULE=('Post hoc after seeing 3/108 donor first colour transfers. No new inference. '
 'At hs25 the bidirectional full swaps fill all four cells (A natural i,B i prefix j end, '
 'C j prefix i end,D natural j); prefix includes positions, sequence length and mask. '
 'Use i<j only. Last L=((B-A)+(D-C))/2 and prefix P=((C-A)+(D-B))/2 sum to D-A. '
 'Compute projection of L on D-A by total inner product, also interference norm, '
 'per stage hs25..40 last state, z34 U9998, 11 centered logsumexp and donor-minus-own '
 'colour score. Pair joint first-token winner retention. Show correct-natural distinct '
 'subset and same input length and common noun span length controls, plus all pairs. '
 'Track exact frozen gallery matching from hs25 to hs40 for full exchange. '
 'Report descriptive equal-length persistence only if >=10 different species pairs and '
 'both output colours follow prefix for >=.75 unordered comparisons; too small otherwise. '
 'No independent causal attribution to a specific word or head. CPU 900s, 1GiB.')
def design():
    return sh.design(__file__,[HERE/'p4467_swap.py',HERE/'p4467_trace.py',HERE/'p4467_contrast.py'],
        'P4467 利用双向末位交换重建前缀与末位四格，定位物种身份回转和颜色分差',
        '保持 B24 末位相同后，前缀差异能恢复不同颜色偏好。','从同一对的两个自然态和两个真实交叉态分解，逐层检查残差。',
        RULE,'cube',dict(parent=REF))
def prior():
    b.prior(sw);b.prior(nat);need(file_sha(tr.D/'index.json')==sw.sr.REF,'trace')
    need(file_sha(sw.D/'index.json')==REF,'source')
def compute(q,s):save(D/'receipt.json',dict(source=REF))
def gallery(l,perm):
    former=f64(np.concatenate([sh.field(l,b.r.D,t)[:,3] for t in ['pilot','main']]))
    center=former.reshape(128,8,2,-1).mean((0,2))
    with np.load(sw.D/f'hs{l}.npz') as f:
        A=f64(f['base']);B=f64(f['all'])
    V=np.empty((896,112))
    for j in range(8):
        idx=tr.positions(j)
        V[idx]=tr.normalize(B[idx]-center[j])@tr.normalize(A[tr.positions(j^7)]-center[j^7]).T
    best=V.argmax(1)
    best[(V==V.max(1,keepdims=True)).sum(1)>1]=-1
    goal=np.arange(896)//16*2+np.arange(896)%2
    return A,B,best==goal,best==goal[perm]
def stats(A,B,i,j):
    a,b0,c,d=A[i],B[i],B[j],A[j]
    if a.ndim==1:a,b0,c,d=[v[:,None] for v in (a,b0,c,d)]
    E=d-a;L=((b0-a)+(d-c))*.5;P=((c-a)+(d-b0))*.5;J=d-c-b0+a
    need(np.max(abs(E-P-L),initial=0)<1e-8,'decomposition')
    return dict(total=(E*E).sum(1),last=(L*E).sum(1),pre=(P*E).sum(1),interaction=(J*J).sum(1))
def aggregate(v,mask):
    vals={k:float(y[mask].sum()) for k,y in v.items()}
    total=vals['total']
    return dict(prefix=vals['pre']/total if total else None,last=vals['last']/total if total else None,
                interaction_rel=(vals['interaction']/total)**.5 if total else None)
@threadpool_limits.wrap(limits=5)
def score(q,s,first):
    rows=q['cases'][128:]
    perm=np.load(sw.D/'donors.npy')
    i=np.flatnonzero(perm>np.arange(896));j=perm[i]
    need(len(i)==448 and np.array_equal(perm[j],i),'unordered')
    tab=[json.loads(x) for x in (sw.D/'case_results.jsonl').read_text(encoding='utf8').splitlines() if json.loads(x)['arm']=='all']
    diff=np.array([tab[a]['strict_diff'] for a in i])
    same=np.array([len(rows[a]['ids'])==len(rows[d]['ids']) and len(rows[a]['spans']['N'])==len(rows[d]['spans']['N']) for a,d in zip(i,j)])
    masks=dict(all=np.ones(len(i),bool),diff=diff,equal_diff=diff&same,equal=same)
    counts={}
    for tag,mask in masks.items():
        relevant=i[mask]
        matches=[(tab[a]['after']==tab[a]['before'] and tab[perm[a]]['after']==tab[a]['target'])
                 for a in relevant]
        counts[tag]=dict(n=len(relevant),pairs=len(set(relevant//16)),both_keep=sum(matches))
    groups=[];details=[]
    sources={}
    def record(feature,A,B,own=None,donor=None):
        v=stats(A,B,i,j)
        sources[feature]=v
        for tag,mask in masks.items():
            paired=np.r_[i[mask],j[mask]]
            groups.append(dict(feature=feature,group=tag,**counts[tag],**aggregate(v,mask),
                        own=int(own[paired].sum()) if own is not None else None,
                        donor=int(donor[paired].sum()) if donor is not None else None))
    for l in range(25,41):
        A,B,own,donor=gallery(l,perm)
        if l==25:need(np.array_equal(A[perm],B),'initial')
        record('hs'+str(l),A,B,own,donor)
    with np.load(sw.D/'z9998.npz') as f:record('unit9998',f64(f['base']),f64(f['all']))
    a,d=[np.load(sw.D/(name+'.npz'))['scores'][:,:11].astype(float) for name in ['base','all']]
    record('hue11',a-a.mean(1,keepdims=True),d-d.mean(1,keepdims=True))
    idx=np.arange(896);left=np.minimum(idx,perm)
    first_y=np.array([rows[z]['gold'] for z in left]);next_y=np.array([rows[perm[z]]['gold'] for z in left])
    M=a[idx,next_y]-a[idx,first_y];N=d[idx,next_y]-d[idx,first_y]
    record('label_score',M,N)
    for pos,(x,y) in enumerate(zip(i,j)):
        details.append(dict(case_id=rows[x]['case_id'],other=rows[y]['case_id'],strict_diff=bool(diff[pos]),equal=bool(same[pos]),
            A=float(M[x]),B=float(N[x]),C=float(N[y]),D=float(M[y]),own=tab[x]['before'],donor=tab[y]['before'],
            after_i=tab[x]['after'],after_j=tab[y]['after'],projections={k:[float(v[col][pos]) for col in
               ['total','last','pre','interaction']] for k,v in sources.items()}))
    v=counts['equal_diff']
    return dict(counts=counts,equal_support=v['pairs']>=10 and v['both_keep']>=.75*v['n'],
                scope='Four-cell decomposition. Prefix includes all previous positions and mask.'),details,groups
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score,prior)
