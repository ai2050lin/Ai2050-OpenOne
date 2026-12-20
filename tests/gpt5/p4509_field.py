"""P4509. Real head interventions and native-column transplants, original prompt ending only."""
from p4508_local import *
import p4508_local as prev,p4509_engine as engine
REF='783834dbf8dabb7deb9eb2f08c4c0b37b9df0d6efd7a8b3a8c4be1be1d74e51f'
BASE9=OUT.parent/'p4509'
ROOT=BASE9/'field';D=ROOT/'local'
SCOPE9='P4509 延续用户要求跳过中心归档并继续。仅本轮沿用全离线，无中心查重、登记和上传。'
def quota(d):return check_write(d,1800*2**20)
def prior9():
    bind()
    need(file_sha(OUT/'complete.json')==REF,'P4508')
    z=read(OUT/'complete.json')
    need(file_sha(HERE/'p4508_local.py')==z['runner'] and file_sha(HERE/'p4508_verify.py')==z['script'],'source')
    for m in STAGES:check07(m,z['stages'][m.ROOT.name])
    prior07()
def plan9():
    plan,q,s=plan07(__file__,'field','两头的直接残差和 B34 非白单元',
        '两头输出直接写入量能否保留至 B34 的非白响应，固定下投影列的非白读出能否选出中介单元。',
        '复用原题，主干原末位。同属同部位固定两头，B34 交叉直接位移与其余项，冻结与重算 MLP。只由权重对非白读出的余弦强度排序，排除 9998，按原生乘积做复刻与恢复。',
        'Exposed local discovery only. Ten centered scores primary, first-choice over 11. Both frames, singles and species by part double, native and B28 tail FP32. '
        'D=O28,H6(peer-free)+O30,H5(peer-free). E=Xpair-Xfree-D. Compare to actual X effect at fixed M and whole-treatment effect when recomputed. '
        'Require R>.1 vs target, gain >=.05 and family 95% lower>0 vs cyclic control, delivered RMS ratio .95..1.05. Dominance R>.5 and signed lower>.5. '
        'For subsets target is full rest (all except 9998) in each direction. Preselected primary k128 and single require same thresholds vs cyclic controls and both directions, k128 also vs random and norm 128 on equal number budget. Report doses. 16,1024 descriptive. '
        'Rank by norm of 10 centered mean unembedding rows times final norm scale times B34 down column divided by column norm. No test state used. Primary pass requires all cells; no claims of storage. '
        'Check P4508 endpoints 0,1,12,13,10,11 BF16 exact 15 scores, FP32 max error <1e-4. 4000 family draws seed4475. GPU budget 2700s 1800 MiB.',
        dict(parent08=REF,arms=engine.NAMES,clamps=engine.PINS,exclude=9998,seed_rank=4509,field_limit=1800),
        ['p4508_local.py','p4509_engine.py'],True)
    plan['title']=plan['title'].replace('P4507','P4509')
    plan['dataset']['id']='p4509-field';plan['analysis']['method_version']='p4509-field-v1'
    plan['acquisition']['capture'].update(boundary='B28..34 native terminal attention and MLP states, B34 all gated products, U9998 retained control, 32 challenges. Tail FP32 starts B28.',targets=['B28/H6','B30/H5','B34/U9998'])
    validate_plan(plan);return plan,q,s
def fixture():
    import torch as t
    from types import SimpleNamespace as NS
    t.manual_seed(4509)
    with t.inference_mode():
        for dtype in [t.float32,t.bfloat16]:
            def linear(a,b):return t.nn.Linear(a,b,dtype=dtype,bias=False)
            ml=NS(up_proj=linear(10,10010),gate_proj=linear(10,10010),down_proj=linear(10010,10),act_fn=t.nn.SiLU())
            layer=NS(mlp=ml,post_attention_layernorm=lambda x:x)
            x=t.randn(3,32,10,dtype=dtype)
            for j in range(2,32):x[:,j]=x[:,int(j in engine.PINS)]
            ref=x.clone();dirs=t.randn(3,2,10)
            groups=[t.arange(k) for k in [1,16,128,1024,128,128]]
            out,(pre,dose),r=engine.intervene(t,layer,x,dirs,groups)
            def same_batch(z):
                return ml.down_proj(t.nn.functional.pad(z,(0,0,0,30)))[:,:2]
            m=same_batch(r[3])
            need(t.equal(out[:,2],ref[:,0]+m[:,1]) and t.equal(out[:,3],ref[:,1]+m[:,0]),'cross')
            need(t.equal(x[:,4],x[:,6]) and t.equal(x[:,5],x[:,7]),'direct')
            need(t.isfinite(dose).all() and t.equal(out[:,20:22],out[:,24:26]),'group')
            for j,g in enumerate(groups):
                z=r[3].clone();z[:,:,g]=r[3][:,:,g].flip(1)
                want=ref[:,:2]+same_batch(z)
                need(t.allclose(out[:,16+2*j:18+2*j],want,atol=1e-5),'native product')
def verify_input(q):
    raw=np.load(D/'scores.npz');ref=np.load(probe.D/'scores.npz')
    ix=[0,1,2,3,14,15];iy=[0,1,12,13,10,11]
    err={}
    for k in ('native','tail32'):
        e=np.abs(raw[k][:,ix,:15]-ref[k][:,iy,:15])
        need(np.isfinite(raw[k]).all() and e.max()<(1e-12 if k=='native' else 1.e-4),k+' anchor '+str(e.max()))
        err[k]=float(e.max())
    u=np.load(D/'unit.npy');other=np.load(probe.D/'unit.npy')
    need(np.array_equal(u[:,:2],other[:,:2]),'product')
    z=np.load(D/'product.npy',mmap_mode='r')
    need(np.array_equal(z[:,:,9998],other[:,:2]),'endpoint')
    meta=np.load(D/'rank.npz')
    need(9998 not in meta['order'] and np.isfinite(meta['strength']).all(),'rank')
    return err
def analyze(q):
    err=verify_input(q);tests={};tab=[];ds=np.load(D/'dose.npz')
    for mode,spaces in data07(D):
        for label,z in spaces.items():
            if label=='white':continue
            for tag,x in views07(z):
                j=FRAMES.index(tag.split('_')[0])
                norms=np.sqrt(one99(ds[mode],j).astype(float).mean(0))
                key=mode+'_'+label+'_'+tag
                tests[key]={}
                def measure(name,t,p,c,i,h,matched):
                    v=fit01(q,t,p,c)
                    dose=float(norms[i]/max(norms[h],1e-15))
                    gain=bool(v['gain'][0]>=.05 and v['gain'][1]>0)
                    ok=bool(v['R'][0]>.1 and gain and (not matched or .95<=dose<=1.05))
                    v.update(qualified=ok,dose=dose,matched=matched,dominant=bool(ok and v['R'][0]>.5 and v['signed'][1]>.5))
                    tests[key][name]=v
                    tab.append(dict(target=key,arm=name,R=v['R'][0],low=v['R'][1],high=v['R'][2],gain=v['gain'][0],gain_low=v['gain'][1],dose=dose,passed=ok))
                for name,i,h,t0 in [('fixedD',4,12,3),('fixedE',5,13,3),('D',6,10,1),('E',7,11,1),('D28',8,9,1),('D30',9,8,1)]:
                    measure(name,x[t0]-x[0],x[i]-x[0],x[h]-x[0],i,h,i<8)
                for a,s in enumerate(['copy','restore']):
                    def delta(i):return (x[i+a]-x[a])*(1-2*a)
                    for i,h in [(16,30),(18,26),(20,28),(20,24),(20,26),(22,26),(24,26)]:
                        measure(engine.NAMES[i].split('_')[0]+'_'+s+'_'+engine.NAMES[h].split('_')[0],
                            delta(14),delta(i),delta(h),i+a,h+a,h>=28)
    return dict(anchors=err,tests=tests),en.records(D,q),tab
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['fixture','local','verify'])
    action=arg.parse_args().action;bind();quota(BASE9);BASE9.mkdir(exist_ok=True)
    if action=='fixture':fixture();return print('CPU fixture OK')
    print(parent.now(),'input checks',flush=True)
    plan,q,s=plan9()
    record=dict(phase=4509,exception=SCOPE9,plan=digest(plan),reference=REF,receipt=None,run_id=None,offline=True,runner=file_sha(Path(__file__)))
    if action=='local':
        ROOT.mkdir(exist_ok=True);b.host.freeze(ROOT/'offline_plan.json',plan);b.host.freeze(ROOT/'local_scope.json',record)
    need(read(ROOT/'offline_plan.json')==plan and read(ROOT/'local_scope.json')==record,'scope')
    prior9()
    if action=='local':
        with GpuLease():
            D.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(D))
            ix=dict(state='failed',start=parent.now(),**record)
            try:
                save99(D,q,REF);save(D/'selection.json',s)
                engine.trace(D,q,gpu_entry,quota)
                b.host.write(D,*analyze(q),first=True)
                need(plan9()[0]==plan,'drift');ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(end=parent.now(),files=src.inventory(D));save(D/'index.json',ix)
    ix=read(D/'index.json')
    need(ix['state']=='completed' and all(ix[k]==v for k,v in record.items()) and src.inventory(D)==ix['files'],'index')
    if action=='verify':b.host.write(D,*analyze(q),first=False)
    print(parent.now(),file_sha(D/'index.json'),flush=True)
if __name__=='__main__':main()
