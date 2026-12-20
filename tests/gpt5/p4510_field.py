"""Offline only. Freeze the decision rules before observing the 32-arm run."""
from p4510_engine import *
REF9='36f6d50e855517783b0b6f505b2aa6cf0a0099af91075575eff8e98555bf7d9a'
SCOPE10='按用户继续离线并跳过中心归档。本轮无中心查重、登记、上传或回执。'
def protocol10():
    p,q,s=plan9()
    return dict(phase=4510,scope=SCOPE10,receipt=None,offline=True,reference=REF9,prior_plan=digest(p),
        input_selection=digest(s),dataset=digest(q),code={k:file_sha(HERE/k) for k in ['p4510_field.py','p4510_engine.py']},
        snapshot=q['snapshot'],arms=ARMS,trio=TRIO,example_rows=[85,1103,841],
        hypothesis='Static projection onto the effective B34 up rows of three products can predict a sparse set at B31..33 whose in-place swap transfers color response. Separately test up vs gate in the three B34 products.',
        method='Qwen3-14B. Existing exposed P4508 pairs only. Intervene on the terminal, recompute downstream. F untreated. T clamps B28/H6 and B30/H5 to other species. Even copies from T into F, odd restores F into T. At each assigned layer use unmodified donor endpoints, recipient remaining dimensions recomputed. B34 holdUp/holdGate duplicates all then restores only original recipient up/gate on the three units. Native from post30 and separate FP32 tail from B28 with native prefix. Save full z endpoints. No parameter write.',
        rankings='Per-layer 2-norm of effective B34 trio up rows times down column divided by down column norm. k128 primary, k16 and 1024 diagnostic. Compare against top norm, uniform 4510+layer and cyclically shifted realized M difference. No readout data used for selection.',
        forecast='Before B34 intervention, predict native delta for gate/up preactivations and z from sum over layers of endpoint dz multiplied by effective B34 rows times Wdown / original RMS. Ignore feedback and rounding. Score against recomputed delta. R>.5, family lower>0 for up & product in every frame, both ways, single and double.',
        rule='R=1-SSE/target energy. For k128 vs full B31..33 test R>.10 and R gain>=.05, lower>0 vs each of random, norm, roll. Require roll/full candidate dose ratio in [.95,1.05] over summed squared delivered M, per frame and direction. For up-only vs trio same gates against gate-only (factor comparison, doses reported, no equal-dose claim). Strong if also R>.5 and signed lower>.5. All 16 ten-color cells, frames x single/double x precisions x ways. Show 11, branch interaction, all vs T and residual after restoring up/gate descriptively. P4508 natural 4-way alias gates applied per layer and pooled k128 vs norm, random and all. No identity or storage claim solely from swaps.',
        endpoints='BF16 score anchors at 0,1,22,23 first 15 exact vs P4509; FP32 max error <1e-4. Top endpoints among 11 must agree across both precisions. Report responses on stable 168 flower rows, not fruit correctness. 4000 family draws seed4475. No new confirmation or edit.',
        resources='one CUDA, 2700s max, workspace reserve 1800MiB, CPU scoring and audits offline.'),q
def preflight():
    bind();quota(BASE10)
    need(file_sha(BASE9/'complete.json')==REF9,'P4509')
    ix=read(BASE9/'complete.json')
    need(file_sha(BASE9/'audit.json')==ix['audit'] and file_sha(HERE/'verify_p4509_bridge.py')==ix['bridgeCode'],'source')
    need(all(file_sha(HERE/k)==v for k,v in read(BASE9/'audit.json')['scripts'].items()),'snapshot')
    plan,q=protocol10()
    for name,d,inv in [('field',D,src.inventory(D)),('split',L,inventory())]:
        p=read(d/'index.json')
        need(file_sha(d/'index.json')==ix['field'][name] and p['state']=='completed' and p['files']==inv,'prior '+name)
    need(read(D/'index.json')['plan']==plan['prior_plan'] and len(ARMS)==32 and len(testrows(q))==1360,'selection')
    return plan,q
def anchors():
    a=np.load(D10/'scores.npz');b0=np.load(L/'cells'/'scores.npz');r={}
    for k in ('native','tail32'):
        err=float(abs(a[k][:,[0,1,22,23],:15]-b0[k][:,[0,1,6,7],:15]).max())
        need(np.isfinite(a[k]).all() and err<(1e-12 if k=='native' else 1.e-4),k+' anchor '+str(err))
        r[k]=err
    w=np.load(D10/'detail.npz')
    for name in ('product','gate','up'):
        need(np.array_equal(w['native_'+name][:,:2],f64(np.load(D/(name+'.npy'),mmap_mode='r')[:,:,TRIO])),'anchor '+name)
    return r
def verify10(plan):
    ix=read(D10/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(D10) and ix['plan']==file_sha(R10/'offline_plan.json')==digest(plan)
         and ix['anchors']==anchors(),'field index')
    return ix
def fixture():
    import torch as t
    from types import SimpleNamespace as NS
    t.manual_seed(4510)
    with t.inference_mode():
        for dtype in [t.float32,t.bfloat16]:
            def linear(a,b):return t.nn.Linear(a,b,dtype=dtype,bias=False)
            ml=NS(up_proj=linear(10,17408),gate_proj=linear(10,17408),down_proj=linear(17408,10),act_fn=t.nn.SiLU())
            layer=NS(mlp=ml,post_attention_layernorm=lambda x:x)
            x=t.randn(3,2,10,dtype=dtype).repeat(1,16,1);idx=[t.arange(k) for k in [128,16,1024,128,128]]
            for l in range(31,35):
                v=[];r=edit(t,layer,x,l,idx,v)
                z=ml.act_fn(ml.gate_proj(x))*ml.up_proj(x)
                j=idx[0] if l<34 else TRIO
                z[:,:,j]=z[:,:,j].reshape(3,16,2,-1).flip(2).reshape(3,32,-1)
                y=x+ml.down_proj(z)
                a=4 if l<34 else 22
                need(t.equal(r[:,a:a+2],y[:,a:a+2]) and t.equal(r[:,:2],(x+ml(x) if callable(ml) else x+ml.down_proj(ml.act_fn(ml.gate_proj(x))*ml.up_proj(x)))[:,:2]),'fixture')
                if l==34:need(t.equal(v[0][4][:,24:26],v[0][4][:,26:28].flip(1)),'cross')
    print('fixture OK')
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['fixture','local','check'])
    a=arg.parse_args().action
    if a=='fixture':
        bind();quota(BASE10);return fixture()
    plan,q=preflight()
    if a=='local':
        BASE10.mkdir(exist_ok=True);R10.mkdir(exist_ok=True)
        b.host.freeze(R10/'offline_plan.json',plan)
        print(parent.now(),'frozen',digest(plan),flush=True)
        with GpuLease():
            D10.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(D10))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                compute(q);ix['anchors']=anchors();ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(D10),end=parent.now());save(D10/'index.json',ix)
    print(parent.now(),verify10(plan)['anchors'],file_sha(D10/'index.json'))
if __name__=='__main__':main()
