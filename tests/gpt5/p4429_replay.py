"""Registered analysis_only replay. python -B ... selftest uses synthetic arrays only."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key]='1'
import itertools, json, sys, time, shutil, traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import check_write, checked_dir
from deploy.test_archive_client import Client, save, runtime_identity, digest, file_sha, validate_plan

BASE=ROOT/'tests/gpt5/result'
SOURCE=BASE/'routine-work/run-0jj51apu'
OUT=BASE/'p4429/replay-v1'
DIMS=(3,6,3,5)
KEYS='sepc'
PAIRS=['sp','sc','pc','se','ep','ec']
COLORS='红黄绿白黑'
START=time.monotonic()
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def log(phase,i,n,started):
    t=time.monotonic()
    s=f'{phase} {i}/{n} elapsed={t-START:.1f}s step_eta={(n-i)*(t-started)/max(i,1):.1f}s'
    print(s,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:
        print(s,file=f,flush=True)

def truncate(t,r):
    u,s,v=np.linalg.svd(t,full_matrices=False)
    a=(u[:,:r]*s[:r])@v[:r]
    return a,dict(rank=int(np.sum(s>1e-10*s[0])),tail=float(np.sum(s[r:]**2)/max(s@s,1e-20)))

def design():
    codes=np.indices(DIMS).reshape(4,-1).T
    # Orthonormal contrasts: feature coefficients and full centred level table
    # have identical nonzero singular values, regardless of reference level.
    M={}
    for k,d,c in zip(KEYS,DIMS,codes.T):
        basis=np.linalg.qr(np.eye(d)[:,:-1]-1/d)[0]
        M[k]=basis[c]
    x=np.column_stack((np.ones(len(codes)),*M.values()))
    spans={'F1':x.shape[1]}
    parts={}
    for key in PAIRS:
        block=np.einsum('ij,ik->ijk',M[key[0]],M[key[1]]).reshape(len(codes),-1)
        off=x.shape[1]
        x=np.column_stack((x,block))
        parts[key]=slice(off,x.shape[1])
        if key=='pc': spans['F2']=x.shape[1]
    spans['F3']=x.shape[1]
    return x,spans,parts,codes

def predict(x,spans,parts,y,mask):
    A=x[~mask]; X=x[mask]; T=y[~mask]
    pred={'F0':np.broadcast_to(T.mean(0),(len(X),T.shape[1]))}
    for name,n in spans.items():
        inv=np.linalg.pinv(A[:,:n])
        assert np.max(abs(inv@A[:,:n]-np.eye(n)))<1e-9
        beta=inv@T
        pred[name]=X[:,:n]@beta
    diag={}
    for name in ('se','ep','ec'):
        col=parts[name]
        for rank in (1,2,4,8):
            method=f'r{rank}'
            t=beta[col]
            small,r=truncate(t,rank)
            delta=X[:,col]@(small-t)
            pred[method]=pred.get(method,pred['F3'])+delta
            diag[name+method]=dict(r,delta_norm=float(np.linalg.norm(delta)))
    return pred,diag

def rank_study(H,out):
    x,spans,parts,codes=design()
    y=H.reshape(270,-1)
    t=time.monotonic(); diagnostics=[]; totals={}
    for n,block in enumerate(np.ndindex(*DIMS[1:]),1):
        m=np.all(codes[:,1:]==block,axis=1)
        pred,diag=predict(x,spans,parts,y,m)
        assert len(diag)==12 and all(diag[k+'r1']['tail']>0 for k in PAIRS[-3:])
        diagnostics.append(dict(block=block,rank=diag))
        losses={k:np.sum((a-y[m])**2,axis=1) for k,a in pred.items()}
        for k,l in losses.items(): totals[k]=totals.get(k,0)+float(l.sum())
        for j,index in enumerate(np.flatnonzero(m)):
            print(json.dumps(dict(case_id=f'grid-{index}',block=block,sse={k:float(v[j]) for k,v in losses.items()})),file=out)
        if n%15==0:log('LS',n,90,t)
    rel={k:s/totals['F0'] for k,s in totals.items()}
    assert abs(rel['F1']-.338)<.0001 and abs(rel['F3']-.1865)<.0001
    save(OUT/'rank.json',diagnostics)
    return dict(rel=rel,gain=1-rel['F3']/rel['F1'],rank2_cost=rel['r2']/rel['F3'],
                rank2_within_2pct=rel['r2']<=1.02*rel['F3'])

def interaction(H,axis):
    grid=H.mean(axis=tuple(k for k in range(4) if k not in (1,axis)))
    if axis==0:grid=grid.transpose(1,0,2)
    return grid-grid.mean(1,keepdims=True)-grid.mean(0,keepdims=True)+grid.mean((0,1),keepdims=True)

def basis(R):
    M=R.reshape(len(R),-1)
    s,u=np.linalg.eigh(M@M.T)
    assert s[-3]>1e-12*s[-1]
    return (u[:,-3:]/np.sqrt(s[-3:])).T@M

def roll(R,shifts):
    return np.stack([np.roll(row,int(k),axis=-1) for row,k in zip(R,shifts,strict=True)])

def alignment(H,N=2000):
    rng=np.random.default_rng(4429)
    stats={}; arrays={}
    for axis,key in [(0,'se'),(2,'ep'),(3,'ec')]:
        full=interaction(H,axis)
        vals=np.zeros((N,2))
        observed=[]; t=time.monotonic()
        for i in range(6):
            # Refit on 5 entities. Full row direction = 5/6 * (held profile - train mean).
            R=interaction(np.delete(H,i,axis=1),axis)
            B=basis(R)
            row=full[i]/np.linalg.norm(full[i])
            observed.append(float(np.linalg.norm(B@row.ravel())))
            # Separate slot permutation of held-out labels (coordinate geometry preserved).
            permutations=list(itertools.permutations(range(len(row))))
            scores=np.array([np.linalg.norm(B@row[list(p)].ravel()) for p in permutations])
            vals[:,1]+=rng.choice(scores,N)/6
            for j in range(N):
                sh=roll(R,rng.integers(0,R.shape[-1],len(R)))
                vals[j,0]+=np.linalg.norm(basis(sh)@row.ravel())/6
            log('align_'+key,i+1,6,t)
        avg=float(np.mean(observed))
        assert abs(avg-{'se':.3736,'ep':.3971,'ec':.4026}[key])<1e-4
        stats[key]=dict(mean=avg,folds=observed)
        for j,test in enumerate(['shift','slot']):
            stats[key][test]=dict(q999=float(np.quantile(vals[:,j],.999)),
                                 p=(1+int((vals[:,j]>=avg).sum()))/(1+N))
            arrays[key+'_'+test]=vals[:,j]
    np.savez(OUT/'nulls.npz',**arrays)
    return stats

def bias(base,old,new,margin):
    a=base.copy()
    for i,(b,c,m) in enumerate(zip(old,new,margin,strict=True)):
        a[i,:,c]+=m/2
        a[i,:,b]-=m/2
    return a

def paired(A,old,new,protect,eligible):
    w=A.argmax(-1)
    ok=(w[:,1]==new)&eligible
    keep=(w[:,0]==protect)&eligible
    return np.stack((ok,keep,ok&keep),axis=1)

def evaluate(out):
    reg=read(SOURCE/'arms_reg.json'); rows=reg['items']
    for i,x in enumerate(rows):
        assert reg['queries'][2*i:2*i+2]==[x['ctx']+k+'是' for k in ('皮','瓤')]
    with np.load(SOURCE/'raw_arms.npz') as z:
        arms={k[2:]:z[k].astype(float).reshape(17,2,5) for k in z.files if k.startswith('m_')}
    base=arms['a0']
    old,new,protect=[np.array([COLORS.index(x[key]) for x in rows]) for key in ('c2','cstar','c1')]
    ents=np.array([x['e'] for x in rows])
    eligible=(base[:,0].argmax(1)==protect)&(base[:,1].argmax(1)==old)
    assert eligible.all()
    idx=np.arange(len(rows))
    def gap(a):return a[idx,1,new]-a[idx,1,old]
    for arm in ('a1','a1d2','a1d4'):
        d=gap(arms[arm])-gap(base)
        # Shared dose learned without the entity being evaluated. Both questions get identical offsets.
        dose=np.array([d[ents!=e].mean() for e in ents])
        arms['bias_'+arm]=bias(base,old,new,dose)
        assert np.allclose(gap(arms['bias_'+arm])-gap(base),dose)
        arms['pooled_'+arm]=bias(base,old,new,np.full(len(rows),d.mean()))
    score={k:paired(a,old,new,protect,eligible) for k,a in arms.items()}
    counts={k:s.sum(0).tolist() for k,s in score.items()}
    assert counts['a1d4'][:2]==[12,11] and counts['a4d4'][:2]==[17,17]
    for i,row in enumerate(rows):
        print(json.dumps(dict(case_id=f'pair-{i}',item=row,eligible=bool(eligible[i]),
                         scores={k:s[i].astype(int).tolist() for k,s in score.items()},
                         logits={k:a[i].tolist() for k,a in arms.items()}),ensure_ascii=False),file=out)
    return dict(n=int(eligible.sum()),columns=['flip','keep','joint'],counts=counts,oracle='a4d4',
                target_margin_delta={k:float((gap(a)-gap(base)).mean()) for k,a in arms.items()})

def selftest():
    x,spans,parts,codes=design()
    mask=np.all(codes[:,1:]==(1,1,1),axis=1)
    rng=np.random.default_rng(44)
    for rank in [0,1,6]:
        coef=np.zeros((x.shape[1],8))
        coef[:spans['F1']]=rng.normal(size=(spans['F1'],8))
        coef[parts['ep']]=rng.normal(size=(10,rank))@rng.normal(size=(rank,8))
        y=x@coef
        p,d=predict(x,spans,parts,y,mask)
        assert np.allclose(p['F3'],y[mask]) and np.allclose(p['r8'],y[mask])
        assert np.allclose(p['r1'],y[mask])==(rank<2)
        assert np.allclose(p['F1'],y[mask])==(rank==0)
    R=np.arange(48).reshape(3,2,8)
    assert np.array_equal(roll(R,[1,2,3])[:,:,0],R[np.arange(3),:,[7,6,5]])
    A=np.array([[[2.,0,0],[2.,0,0]]])
    z=bias(A,[0],[1],[4.])
    assert np.array_equal(z[0,0],z[0,1]) and (z[0,0,1]-z[0,0,0])==2
    assert paired(z,[0],[1],[0],[True]).tolist()==[[True,False,False]]
    print('synthetic: additive, rank1, high rank, full recovery, slot roll, symmetric bias and joint gates OK')

def main():
    selftest()
    if sys.argv[1:]==['selftest']:return
    if len(sys.argv)!=4 or sys.argv[1:3]!=['registered','--token-file']:
        raise SystemExit('Use selftest or registered --token-file PATH')
    check_write(OUT,64*2**20)
    assert not OUT.exists(), 'Use a new version or resume upload from existing files'
    parent=read(SOURCE/'server-receipt.json')
    assert parent['archive_state']=='server_verified' and parent['readback_verified']
    plan=read(SOURCE/'protocol.json')
    assert digest(plan)==parent['plan_sha256']
    source_id=parent['run_id']
    script=Path(__file__).resolve()
    criteria='90-fold centred orthonormal pair LS vs additive, 5% improvement, r2/F3<=1.02, r1/r4/r8 descriptive. Six LOEO top3 row alignment, 2000 independent W shifts and held-slot permutations; compare q999 separately. 17 paired flips, protection and joint counts; both-query bias ±mean target shift/2 excluding the entity; pooled descriptive only. All previously exposed.'
    plan.update(title='P4429 校正 P4425 逐行移位、P4426 对称偏置、P4427 真降秩',
        objective='跨实体对齐、逐例改瓤保皮、已知实体留组合的预测成本',
        hypothesis='二阶交互增益超过 5%，二阶交互秩二保真，配对修改可保护另一部分。',
        principle='仅复用已归档原场，零模型前向。按实体留一校准偏置，中心化正交编码拟合二阶表。',
        alternatives='均匀方向偏置、空降秩分支、槽词身份、少量样本与共享高能量坐标。', criteria=criteria,
        analysis=dict(method_version='p4429.replay.v1',code_sha256=file_sha(script),scoring_sha256=digest(criteria),
                      selection=dict(preregistered_limits='retrospective only',seed=4429,source_id=source_id,
                      source_manifest=parent['manifest_sha256'],runtime=digest(runtime_identity())),
                      required_artifact_roles=['native_field','evidence']))
    for key in ['entrypoint_sha256','execution_args','questions_file_sha256']:plan.pop(key,None)
    validate_plan(plan)
    cli=Client(token_file=Path(sys.argv[3]))
    pf=cli.preflight(plan)
    checked_dir(OUT,64*2**20)
    save(OUT/'preflight.json',pf)
    rid='p4429-replay-'+str(time.time_ns())
    record=cli.start(pf,rid,'analysis_only','原门不可达、秩截断未执行、零假设移位错误，重新检验三项。仅复用已核验的历史导入。',source_id)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=source_id,run_id=rid,identity=runtime_identity(),server=record['preflight_id']))
    shutil.copyfile(script,OUT/'test.py')
    shutil.copyfile(SOURCE/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        log('source',0,1,START)
        for f in parent['artifacts']:
            if f['name'] in ['states_glm.npz','raw_arms.npz','arms_reg.json','questions.json']:
                assert file_sha(SOURCE/f['name'])==f['sha256']
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as out:
            scores=evaluate(out)
            with np.load(SOURCE/'states_glm.npz') as z:
                H=z['states'][39,:270,:].reshape(*DIMS,-1).astype(float)
            rank=rank_study(H,out)
            tests=alignment(H)
        report=dict(scores=scores,rank=rank,alignment=tests,scope='retrospective only; no new GLM samples')
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        log(status,1,1,START)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.json':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','nulls.npz':'derived','rank.json':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=f,role=r,retention='core') for f,r in roles.items() if (OUT/f).exists()]))
        receipt=cli.submit(rid,manifest,status,json.dumps(report,ensure_ascii=False))
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
