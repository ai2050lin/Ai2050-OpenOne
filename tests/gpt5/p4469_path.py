"""Frozen, equal-length counterfactual prefix reads. CPU audit is independent of the CUDA runner."""
import p4469_pairs as p
from p4469_pairs import (BASE,np,m,r,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,execute,b,nat,INPUTS)
ROOT=BASE/'path';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='d708a0d2a410f88448640b349d992e1d4af4a66206004a9669d241bcdc358f56'
# (name, lower block, inclusive upper, side to patch, scope). Only final-query edges.
ARMS=[('base',25,39,'','all'),('all',25,39,'kv','all'),('null',25,39,'kv','prior')]
for key,start,last in [('25',25,25),('early',25,28),('mid',29,33),('late',34,39),('full',25,39)]:
    for side in ['k','v','kv']:
        if key=='full' and side=='kv':continue
        ARMS.append((key+'_'+side,start,last,side,'all'))
    if key in ['25','early','full']:
        for zone in ['noun','part','suffix','other','matched']:
            ARMS.append((key+'_'+zone,start,last,'kv',zone))
for key,last in [('early',28),('full',39)]:
    for group in range(8):ARMS.append((key+'_g'+str(group),25,last,'kv',str(group)))
ARMS.extend([('clamp',25,39,'kv','all'),('inject',25,39,'','all'),
             ('clampAlt',25,39,'kv','all'),('injectAlt',25,39,'','all')])
NAMES=[a[0] for a in ARMS]
RULE=('P4468 development only. All three frozen P4469 panels, both directions and four frames/order cells. '
 'No labels used for attention selection. Full 64-wide BF16 masks. Hold own hs25 final, replace '
 'donor prefix K only / V only / both (no self) at specified layers and scopes. Prefix cache '
 'remains natural in all layers. Compare to paired full donor prefix response, not donor natural. '
 'Noun, part, suffix after noun excluding part, non-noun, equally many hashed non-noun positions. '
 'Negative prior (strictly before noun), full recomputed prefix at all 15 layers positive and B25 one-step positive. '
 'Require natural 41 endpoints and first full logits identical, crossed states identical to standard '
 'forward, null exact, native B34 gate product. B34 clamp product 9998 to own on full, inject full into base; '
 '9997 adjacent control, not a magnitude match. Save all endpoints, B25 native final query, K,V, O input, hs25 full. '
 'Primary different main, strict both per cell. Same separately. First token only, eleven colors logsumexp. '
 'Technical report here, separate frozen audit of predictions. Full donor prefix must adopt donor >=.5 and '
 '>=20 distinct pairs before grading selective paths. At fixed recipient final, primary early (25-28) '
 'KV, K, V vs full (25-39); also B25 alone, other windows. Signed donor-minus-own score change. '
 'Predeclared descriptive gate: both orders >=.5 projection on full change, >matched by .10, positive '
 'paired bootstrap lower; family/alias confirmation absent. Prefer V to K only if positive V-minus-K '
 'both orders. Other scopes, group heads, 9998 exploratory. No model edits or generalization. '
 'CUDA >=12 GiB free, host >=9 GiB. 18GiB disk. Limit 2700s.')
def design():
    q=p.data();zs=read(p.D/'pairs.json')
    out=[]
    for k,z in enumerate(zs):
        for i,j in zip(z['I'],z['J']):
            for h in [i,j]:
                out.append(dict(**q['cases'][h],panel=z['panel'],pair=k))
    q['cases']=out
    s=dict(pairs=REF,arms=[list(t) for t in ARMS],cases=[x['case_id'] for x in out],seed=4440)
    plan=m.base_plan(__file__,[HERE/x for x in ['p4469_cuda.py','p4469_pairs.py','p4466_run.py','p4466_address.py']],
        'P4469 原生 B25 键值四格、前文分段回读、共享头组与 9998 钳制',
        '固定等长答题末位，检验哪条真实边搬运物名差异。','B25–28 共同换入前文键值后，可恢复至少一半全程回读色差。',
        '修改最后位置访问前文的键值，原模型继续运算。','后续回读、分布外混合状态、标签噪声、同科相关性。',
        RULE,'p4469-path',len(out),q,s,dict(layers=list(range(41)),readouts=['noun','part','newline','answer'],
        batch=8,pad=64,targets=[f'B25/H{i}' for i in range(40)]+['B34/U9998','B34/U9997'],boundary='Qwen3 natural and final-position patch arms'),s)
    plan['acquisition'].update(inputs_sha256=digest([x['ids'] for x in out]),precision='CUDA BF16 native SDPA; FP32 scores')
    plan['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(plan)
    return plan,q,s
def prior():
    need(file_sha(p.D/'index.json')==REF and read(p.D/'conclusion.json')['passed'],'panel')
    b.prior(p);p.prior()
def old_values(rows,file):
    data={(j,t):np.load(d/(t+'_'+file+'.npy'),mmap_mode='r') for j,d in enumerate(INPUTS) for t in ['pilot','main']}
    return np.stack([data[x['srcid'],x['stage']][x['rawindex']] for x in rows])
def score(q,s,first):
    rows=q['cases'];n=len(rows)
    need(read(D/'questions.json')==q and len(NAMES)==len(set(NAMES)),'questions')
    ar=np.load(D/'scores.npy');need(ar.shape==(n,len(NAMES),16) and np.isfinite(ar).all(),'shape')
    check=read(D/'checks.json')
    need(len(check)==41 and all(check),'native')
    for l in range(26,41):
        a=np.load(D/f'last{l}.npy',mmap_mode='r')
        need(a.shape==(n,len(NAMES),5120) and np.array_equal(a[:,0],a[:,2]),'negative')
        if l==26:need(np.array_equal(a[:,1],a[:,NAMES.index('25_kv')]),'B25')
        if l<35:need(np.array_equal(a[:,1],a[:,-4]) and np.array_equal(a[:,0],a[:,-3]),'9998 control')
    x=b.color(ar.reshape(-1,16),q).reshape(n,-1)
    y=np.array([z['gold'] for z in rows]);mate=np.arange(n)^1
    ok=np.array([z['strict'] and rows[i^1]['strict'] and z['panel']=='different' for i,z in enumerate(rows)])
    need((x[ok,0]==y[ok]).all() and np.array_equal(ar[:,0],ar[:,2]),'reference')
    table=[dict(case_id=z['case_id'],pair=z['pair'],panel=z['panel'],other=rows[i^1]['case_id'],gold=HUES[z['gold']],
        strict=bool(z['strict'] and rows[i^1]['strict']),arms=[int(t) for t in x[i]]) for i,z in enumerate(rows)]
    hits=int((x[ok,1]==y[mate[ok]]).sum())
    return dict(arms=NAMES,rows=n,strict=int(ok.sum()),adopt=hits,passed=bool(hits>=.5*ok.sum() and
        len(set(np.flatnonzero(ok)//8))>=20),native=check),table,[dict(arm=k,first_adopt=int((x[ok,j]==y[mate[ok]]).sum())) for j,k in enumerate(NAMES)]
if __name__=='__main__':
    import p4469_cuda as gpu
    execute(src.arguments(),ROOT,design,gpu.run,score,prior,True,18)
