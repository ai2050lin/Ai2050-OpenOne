"""Exposed nonpilot grid, per-case audit and all-coordinate interaction maps."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
import sys, time, json, traceback, shutil, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
def unpack(v):return (v.astype(np.uint32)<<16).view(np.float32)
def readout(q):
    from safetensors import safe_open
    snap=q['snapshot'];root=ROOT/'models/hf'/snap['model']
    files=set()
    def check(name):
        if name not in files:
            assert file_sha(root/name)==snap['hashes'][name]
            files.add(name)
        return root/name
    idx=read(check('model.safetensors.index.json'))['weight_map']
    eps=read(check('config.json'))['rms_norm_eps']
    name='lm_head.weight' if 'lm_head.weight' in idx else 'model.embed_tokens.weight'
    with safe_open(check(idx[name]),framework='pt',device='cpu') as sf:
        W=sf.get_tensor(name)[q['design']['color_ids']].float().numpy()
    with safe_open(check(idx['model.norm.weight']),framework='pt',device='cpu') as sf:
        g=sf.get_tensor('model.norm.weight').float().numpy()
    return (W[1]-W[0])*g,eps
def contrast(x):
    return (x[:,:,2]-x[:,:,3]-x[:,:,4]+x[:,:,5])*.5
def review(q,src,f):
    rows=q['cases']; n=len(rows); names=q['design']['colors']
    rec=[json.loads(s) for s in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(r['case_id']==a['case_id'] for r,a in zip(rows,rec,strict=True))
    z=np.asarray([r['scores'][:4] for r in rec],np.float32)
    win=np.where((z==z.max(1,keepdims=True)).sum(1)==1,z.argmax(1),-1)
    gold=np.array([names.index(r['answer']) for r in rows])
    assert np.array_equal(win==gold,[r['ok'] for r in rec])
    good=(win==gold).reshape(-1,6)
    base=good[:,:2].all(1)
    new=np.array([names.index(r['new']) for r in rows])
    old=np.array([names.index(r['old']) for r in rows])
    m=(z[np.arange(n),new]-z[np.arange(n),old]).reshape(-1,6)
    D=(m[:,2]-m[:,3]-m[:,4]+m[:,5])*.5
    frame=np.array([r['frame'] for r in rows])
    split=np.array([r['split'] for r in rows])
    table={};example={}
    for k in range(6):
        mask=base&(frame[::6]==k)
        ix=np.flatnonzero(mask)[:,None]*6+np.array([3,4])
        col=win[ix]
        a=int((col==new[ix]).sum());b=int((col<0).sum())
        fail=int((col!=old[ix]).sum())
        table[str(k)]=dict(n=int(mask.sum()),error=fail,new=a,tie=b,other=fail-a-b,
               positive_D_failed=int((mask&(D>0)&~good[:,2:].all(1)).sum()),
               color_broadcast=int((win.reshape(-1,6)[mask,2:]==new[::6][mask,None]).all(1).sum()))
    ex=next(i for i,r in enumerate(rows) if (r['g'],r['i'],r['frame'],r['k'],r['order'])==(7,0,5,0,0))
    def words(x):return ''.join(names[v] if v>=0 else '并' for v in x)
    example=dict(id=rows[ex]['family_id'],object=rows[ex]['e'],text=rows[ex+2]['text'],words=words(win[ex:ex+6]),
                 gold=words(gold[ex:ex+6]),m=m[ex//6].tolist(),D=float(D[ex//6]))
    step('fields',1,5)
    anchor=np.load(src/'anchors.npz')
    ids=anchor['idx']*6
    h=unpack(anchor['fields'][:,:,:,-1,:])
    last=unpack(np.load(src/'query.npz')['last'])
    assert np.array_equal(h[-1],last[ids[:,None]+np.arange(6)])
    assert all(rows[i]['k']==0 for i in ids)
    assert np.isfinite(last).all()
    raw=contrast(h)
    assert not raw[0].any()
    u,eps=readout(q)
    normalized=h/np.sqrt(np.mean(h*h,axis=-1,keepdims=True)+eps)
    account=contrast(normalized)*u
    final_error=float(abs(account[-1].sum(-1)-D[ids//6]).max())
    # Decoder-only. Shared initial prefix and query-independent target prefix are identical in the tree.
    assert np.array_equal(anchor['fields'][:,:,2,:6],anchor['fields'][:,:,3,:6])
    assert np.array_equal(anchor['fields'][:,:,4,:6],anchor['fields'][:,:,5,:6])
    np.savez_compressed(OUT/'map.npz',raw=raw,scaled=contrast(normalized),account=account,u=u,
                       rms=np.sqrt((raw**2).mean(2)),ids=ids)
    step('forecast',2,5)
    # Only observable initial colour and the colour actually named by an operation may enter.
    eye=np.eye(4)
    op=np.array([r['op'] for r in rows])
    role=np.array([r['role'] for r in rows])
    order=np.array([r['order'] for r in rows])
    match=(op==role+1)
    visible=eye[new]*(op>0)[:,None]
    a=np.column_stack([eye[old],visible,np.eye(3)[op],role,order,np.eye(6)[frame]])
    X=np.column_stack([np.ones(n),a])
    ij=np.triu_indices(a.shape[1],1)
    XX=np.column_stack([X,a[:,ij[0]]*a[:,ij[1]]])
    routed=np.column_stack([X,match,match[:,None]*visible,match[:,None]*eye[old]])
    tr=split=='disc'
    lo=split=='lock'
    z=z-z.mean(1,keepdims=True)
    data={};fore={};results={}
    for j,(key,B) in enumerate([('main',X),('second',XX),('match',routed)]):
        xv=B[tr]
        p=np.linalg.solve(xv.T@xv+.1*np.eye(B.shape[1]),xv.T).astype('f4')
        G=p@z[tr];H=p@last[tr]
        data[key+'_read']=G;data[key+'_residual']=H
        B=B.astype('f4');pred=B@G
        fore[key]=pred.argmax(1)
        results[key]=dict(dim=B.shape[1],training=int(tr.sum()),test={})
        for name,take in [('confirm',split=='confirm'),('lock01',lo&(frame<2)),('lock45',lo&(frame>=4))]:
            def error(x,y):
                return float(np.sum((x[take]-y)**2,dtype=float)/np.sum((x[take]-x[tr].mean(0))**2,dtype=float))
            results[key]['test'][name]=[float((fore[key][take]==win[take]).mean()),error(z,pred[take]),error(last,B[take]@H)]
        step('fit',j+3,5)
    np.savez_compressed(OUT/'example.npz',**data)
    for i,r in enumerate(rows):
        print(json.dumps(dict(case_id=r['case_id'],pred=int(win[i]),estimate={k:int(v[i]) for k,v in fore.items()})),file=f)
    return dict(model=q['snapshot']['model'],table=table,example=example,forecast=results,
       aggregate=dict(j4=int(good[:,2:].all(1).sum()),all6=int(good.all(1).sum())),
       fields=['winner agreement','logit SSE ratio','raw residual SSE ratio'],anchors=ids.tolist(),
       rms=np.sqrt((raw**2).mean((1,2))).tolist(),readout=account.sum(2).mean(1).tolist(),
       max_abs_error_at_final=final_error,note='BF16 numerical difference explicit. Earlier layers through final head are diagnostics, not model predictions.')
def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='grid'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4431'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='grid'
    sid=par['run_id']
    title='已暴露网格的错误来源、跨层交互和领域外预测'
    crit=('Exposed retrospective diagnostic. Unique colour winner only, conditional collateral error partition and exact six-question reconstruction. '
        'Evaluate on nonpilot grid. Preselected first lock example, index 0 in domain 7, red to yellow in frame 5. '
        'Predict centred four scores and final raw state from visible features: additive, full pairwise, explicit equality and lexical match. '
        'Train nonpilot discovery only, ridge 0.1, compare on confirmation, old and new templates separately. '
        'Eight fixed complete-layer anchors; query-end double contrast, raw pre-normalisation residual and signed readout contributions. No early-layer mechanism claim.')
    plan.update(title='P4431 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='被保护位置的错误可能来自同答新色。条件交互超过浅层基线可改善外推。',
        principle='对已归档大网格的答案逐例复核。对比同一提问和同一指令，查看未归一化状态的双重差分。',
        alternatives='模板和部位词面、词序、颜色先验、输出层可读性与BF16误差。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4431-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','既有汇总未区分误答新色与并列，补查逐行、外部拟合和全层锚点交互，全部材料已开封。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','query.npz','anchors.npz','case_results.jsonl']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        q=read(OUT/'questions.json')
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=review(q,src,f)
        json.dumps(report,allow_nan=False)
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        step(status,1,1)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.json':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','map.npz':'derived','example.npz':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report,ensure_ascii=False))
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
