"""P4470: prospective within the already-exposed P4469 panel. No clean new family claims."""
from threadpoolctl import threadpool_limits
import p4469_path as g,p4469_audit as a
from p4469_path import np,m,need,Path,HERE,src,host,save,read,check_write,file_sha,validate_plan,digest,f64,HUES,execute,b,parent
BASE=g.BASE.parent/'p4470'
ROOT=BASE/'heads';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='4edacaffc1101eac9a184a97c45acc177cf62fe639e166d1c4eca548e3876475'
BL=list(range(25,34));EARLY=BL[:4];MID=BL[4:]
ALL=list(range(40));G1=ALL[5:10]
ARM={'base':{},'all':{l:ALL for l in range(25,40)},'first9':{l:ALL for l in BL},'g1':{l:G1 for l in BL}}
for tag,layers in [('early',EARLY),('mid',MID)]:
    for k in range(8):
        for signs,flag in [('only',True),('except',False)]:
            ARM[tag+'_'+signs+str(k)]={l:[h for h in ALL if (h//5==k)==flag] for l in layers}
for x in BL:
    ARM['layer'+str(x)]={x:G1}
    ARM['omit'+str(x)]={l:G1 for l in BL if l!=x}
for h in G1:
    ARM['head'+str(h)]={l:[h] for l in BL}
    ARM['leave'+str(h)]={l:[i for i in G1 if i!=h] for l in BL}
def flag(A):
    z=np.zeros((40,len(A),40),bool)
    for j,entry in enumerate(A.values()):
        for l,v in entry.items():z[int(l),j,v]=True
    return z
RULE=('All 1096 P4469 aligned rows, development only. Primary 438 strict different flower directions, same 394. '
 'At own evolving final query, apply donor prefix K/V to chosen query heads only, no change to self. '
 '64 conditions. Full includes 25-39, other new arms only 25-33. Early (25-28) and mid (29-33) single '
 'KV groups and all-but-one in that window. G1 single layer and leave layer out vs G1 over nine blocks, '
 'single H5..9 across nine blocks and corresponding leave out. Reuse original head axes, numbering zero based. '
 'Exact BF16 anchor checks per block, saved natural prefix B25. Compare donor-minus-own first token color '
 'family margin changes by projection on full change. Selection on train families only by mean of single '
 'effect and loss if omitted. Split by family with 8192 deterministic candidate partitions maximizing '
 'smaller internal disjoint-pair count, then sum. Test held families no mixed pairs. Need >=20 pairs, '
 'both order effects >=.05 each on test, lower paired 95% for means >0, each window G1 beats mean of 7 '
 'others by >.05 and lower >0 to claim both-window preference. No new biology or blind confirmation. '
 'Strict full word baseline per P4469. Interventions first step only. CUDA BF16 12GiB VRAM, host 9GiB, '
 'disk 8GiB, 2400s. Later test train-selected G1 layer x head intersection vs four peers, K/V and '
 'native coordinate readouts separately, do not assert intersection from whole-axis effects.')
def split(rows):
    names,inv=np.unique([v['family'] for v in rows],return_inverse=True)
    pairs=inv.reshape(-1,8)[:,:2]
    main=np.array([x['panel']=='different' for x in rows[::8]])
    rnd=np.random.default_rng(4470).integers(0,2,(8192,len(names)),dtype=np.int8)
    c=rnd[:,pairs[main]].sum(2)
    u,v=(c==0).sum(1),(c==2).sum(1)
    w=rnd[(np.minimum(u,v)*1000+u+v).argmax()]
    return dict(folds=[['train','cross','test'][int(k)] for k in w[pairs].sum(1)],
                train=names[w==0].tolist(),test=names[w==1].tolist())
def make(entry,extra,title,hyp,rule,tag,q,s,cuda=True):
    plan=m.base_plan(entry,[HERE/x for x in ['p4470_heads.py','p4469_path.py','p4469_audit.py','p4466_run.py',
        'p4469_cuda.py','p4466_address.py']+extra],title,'分开物名读取、身份定位、单元响应及颜色决策。',
        hyp,'冻结分科选择和等预算干预，真实模型内复算。','旧材料、属科相关、分词、并行路径、舍入和相互作用。',
        rule,'p4470-'+tag,len(q['cases']),q,s,dict(layers=list(range(25,41)),readouts=['answer','noun'],batch=8,pad=64,
        targets=['B34/U9998']+[f'B{l}/H{h}' for l in BL for h in G1],boundary='Fixed hs25. Per-query prefix edges and B34 products.'),
        dict(ref=REF,settings=s))
    plan['acquisition'].update(inputs_sha256=digest([v['ids'] for v in q['cases']]),precision='CUDA BF16 SDPA, scores FP32' if cuda else 'CPU FP64 on saved BF16')
    if cuda:plan['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(plan)
    return plan,q,s
def design():
    q=read(g.D/'questions.json')
    s=dict(**split(q['cases']),arms={k:{str(l):v for l,v in z.items()} for k,z in ARM.items()},seed=4440)
    return make(__file__,['p4470_cuda.py'],'P4470 两窗口互补头组、层与五个查询头，B34 上投影',
        '第 1 共享键值组在两窗口均强于等预算组，其效应可进一步定位至单层和查询头。',RULE,'heads',q,s)
def prior():
    need(file_sha(g.BASE/'verification.json')==REF,'source')
    b.prior(g)
    need(read(g.D/'conclusion.json')['passed'],'eligibility')
def dataset(q,s):
    rows=q['cases'];mate=np.arange(len(rows))^1
    y=np.array([v['gold'] for v in rows]);strict=np.array([x['strict'] for x in rows])
    eligible=strict&strict[mate];panel=np.array([x['panel'] for x in rows])
    folds=np.repeat(s['folds'],8)
    groups={'all':eligible&(panel=='different'),'same':eligible&(panel=='same')}
    for part in ['train','test','cross']:
        groups[part]=groups['all']&(folds==part)
    for order in ['NP','PN']:
        groups[order]=groups['test']&np.array([x['order']==order for x in rows])
    return groups,y,y[mate]
def margin(logits,y,t):
    i=np.arange(len(y));out=logits[i,:,t].astype(float)-logits[i,:,y]
    return out-out[:,0:1]
def project(x,ref):
    return x.T@ref/(ref@ref)
def ci(x,ref,mask):
    ids,groups=np.unique(np.flatnonzero(mask)//8,return_inverse=True)
    sums=np.zeros((len(ids),x.shape[1]+1))
    np.add.at(sums,groups,np.column_stack([x[mask],ref[mask]])*ref[mask,None])
    sample=np.random.default_rng(4470).multinomial(len(ids),np.full(len(ids),1/len(ids)),4000)@sums
    boot=sample[:,:-1]/sample[:,-1:]
    return np.quantile(boot,[.025,.975],axis=0)
def summarize(q,s,D,names,raw):
    groups,y,t=dataset(q,s)
    pred=b.color(raw.reshape(-1,16),q).reshape(len(y),-1)
    delta=margin(raw,y,t);ref=delta[:,1]
    z=f64(np.load(D/'z.npy'));dz=z-z[:,:1]
    stats=[]
    for tag,mask in groups.items():
        if tag=='same' or not mask.any():continue
        beta=project(delta[mask],ref[mask]);unit=project(dz[mask],dz[mask,1])
        for j,name in enumerate(names):
            stats.append(dict(group=tag,arm=name,n=int(mask.sum()),pairs=len(np.unique(np.flatnonzero(mask)//8)),
                hit=int((pred[mask,j]==t[mask]).sum()),retain=int((pred[mask,j]==y[mask]).sum()),beta=float(beta[j]),
                z9998=float(unit[j]),same_errors_all=int((pred[groups['same'],j]!=y[groups['same']]).sum())))
    table=[dict(case_id=x['case_id'],other=q['cases'][i^1]['case_id'],pair=i//8,fold=s['folds'][i//8],panel=x['panel'],
        eligible=bool(groups['all'][i] or groups['same'][i]),own=int(y[i]),donor=int(t[i]),first=pred[i].tolist(),
        margin_change=delta[i].tolist(),z9998=z[i].tolist()) for i,x in enumerate(q['cases'])]
    return stats,table,groups,delta,dz
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    names=list(ARM);i=names.index
    raw=np.load(D/'scores.npy')
    cols=['base','all','early_g1']
    need(np.array_equal(raw[:,[0,1,i('early_only1')]],a.load('scores')[:,[g.NAMES.index(k) for k in cols]]),'original scores')
    stats,table,groups,delta,dz=summarize(q,s,D,names,raw)
    old=margin(a.load('scores'),*dataset(q,s)[1:])
    report={'names':names,'windows':{},'selection':{}}
    ref=delta[:,1]
    def eval_test(single,loss,offset):
        score=(single+loss)*.5
        out={}
        for tag in ['train','test','NP','PN']:
            mask=groups[tag]
            vals=np.column_stack([single,loss,score,score-offset])
            beta=project(vals[mask],ref[mask]);lo,hi=ci(vals,ref,mask)
            out[tag]=dict(n=int(mask.sum()),pairs=len(set(np.flatnonzero(mask)//8)),single=float(beta[0]),loss=float(beta[1]),
                avg=float(beta[2]),gap=float(beta[3]),lo=lo.tolist(),hi=hi.tolist())
        return out
    for tag in ['early','mid']:
        whole=old[:,g.NAMES.index(tag+'_kv')]
        S=np.stack([delta[:,i(tag+'_only'+str(k))] for k in range(8)],1)
        T=whole[:,None]-np.stack([delta[:,i(tag+'_except'+str(k))] for k in range(8)],1)
        report['windows'][tag]=eval_test(S[:,1],T[:,1],np.delete((S+T)*.5,1,1).mean(1))
    for k,omit,idx in [('layer','omit',BL),('head','leave',G1)]:
        sel=groups['train'];whole=delta[:,i('g1')]
        S=np.stack([delta[:,i(k+str(j))] for j in idx],1)
        T=whole[:,None]-np.stack([delta[:,i(omit+str(j))] for j in idx],1)
        w=project((S+T)[sel]*.5,ref[sel]);j=int(w.argmax())
        report['selection'][k]=dict(index=idx[j],ranking=w.tolist(),metrics=eval_test(S[:,j],T[:,j],np.delete((S+T)*.5,j,1).mean(1)))
    report['window_gate']=all(x['test']['pairs']>=20 and x['test']['gap']>.05 and x['test']['lo'][3]>0 and
        all(min(x[o]['loss'],x[o]['single'])>=.05 and min(x[o]['lo'][:2])>0 for o in ['NP','PN']) for x in report['windows'].values())
    return report,table,stats
if __name__=='__main__':
    import p4470_cuda as runner
    check_write(BASE,8*2**30);BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,runner.heads,score,prior,True,8)
