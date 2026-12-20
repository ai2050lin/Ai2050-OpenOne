"""P4506. Triage and disjoint localization of a natural inter-species color change."""
from p4505_base import *
import p4505_base as prev05,p4505_plain as pl,p4505_report as rp,p4505_natural as nat
BASE=prev05.BASE.parent/'p4506'
REF06='2c5c268f40b9282fe10498fcaea375ed4408a8162e144632efe083572bc7db51'
EX06=['p4505_'+k+'.py' for k in 'routing bank repair compare windows forecast alias natural plain joint report verify'.split()]+['p4506_base.py']
def plan06(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan05(entry,key,title,hyp,method,rule,dict(parent05=REF06,**settings),EX06+list(extra),gpu)
    plan['title']=plan['title'].replace('P4505','P4506')
    tag='p4506-'+key
    plan['dataset'].update(id=tag,exposure='P4505 exposed plant questions. Two names and frames. Within-family repeats, no new lockbox.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='首二差、舍入、物名长度与拼写、末位背景、同属近邻、共同部位、输出幅度和多路径交互。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B28/H7','B30/H5','B30/H6','B34/U9998'],boundary='Natural questions, terminal before block, no external cue. 11 color scores, native U9998, FP32 tail from B28. '+key)
    validate_plan(plan);return plan,q,s
def prior06():
    path=prev05.BASE/'audit.json'
    need(file_sha(path)==REF06,'P4505')
    z=read(path);need(file_sha(HERE/'p4505_verify.py')==z['script'],'verify')
    prior05()
    for k,v in z['stages'].items():
        d=prev05.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def old06(mode):
    x=np.load(pl.D/'scores.npz')[mode][:,1::2,:11].astype(float)
    return dict(origin=x[:,0],target=x[np.arange(N)^2,0],**{k:pl.get(x,2,k) for k in ['N','S','NV','NK','C']})
def sub06(q):
    i=np.arange(N);nr=lengths(q)[1];ok=jt.rowsets(q)[i%680//8]
    return dict(all=i>=0,stable=ok,stableFlower=ok&(i%8<4),equal=nr==nr[i^2],unequal=nr!=nr[i^2],
                flower=i%8<4,fruit=i%8>=4,taxon=i%2==0,common=i%2==1,original=i<680,rewrite=i>=680)
def margin(x):
    a=np.sort(x,axis=-1);return a[...,-1]-a[...,-2]
# For P4506 only. User elected local analysis after the network preflight failed.
# No fabricated receipts, no changes to past runner or center policy.
EXEMPT='本轮免除查重，完全离线执行并跳过归档'
def launch06(root,design,compute,score,prior,gpu):
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','local','verify']);args=p.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
    live.disk(root);d=root/'local';plan,q,s=design();name=root.name
    need(root.parent==BASE and BASE.name=='p4506','offline scope')
    validate_plan(plan);root.mkdir(exist_ok=True)
    frozen=root/'offline_plan.json'
    record=dict(exception=EXEMPT,plan=digest(plan),reference=REF06,receipt=None,run_id=None,offline=True)
    if args.action!='verify':
        b.host.freeze(frozen,plan);b.host.freeze(root/'local_scope.json',record)
    need(read(frozen)==plan and read(root/'local_scope.json')==record,'plan')
    if args.action=='plan':return print(name,'offline plan',digest(plan))
    prior()
    if args.action=='local':
        with (GpuLease() if gpu else nullcontext()):
            d.mkdir()
            os.environ.update(AI2050_TEST_WORK_DIR=str(d))
            ix=dict(state='failed',start=parent.now(),scope=plan['criteria'],**record)
            try:
                save(d/'selection.json',s);compute(q,s)
                b.host.write(d,*score(q,s,True),first=True);need(plan==design()[0],'drift')
                ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(end=parent.now(),files=src.inventory(d));save(d/'index.json',ix)
    index=read(d/'index.json')
    need(index['state']=='completed' and index['files']==src.inventory(d) and index['plan']==digest(plan),'inventory')
    if args.action=='verify':b.host.write(d,*score(q,s,False),first=False)
    print(name,'verified offline',file_sha(d/'index.json'))
def runner06(d,seconds=2700):
    import torch as t,psutil,p4440_order as old
    from p4469_cuda import memory
    old.t=t;old.shared=memory;t.manual_seed(4440);t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False;start=time.monotonic()
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=(f'{parent.now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        need(sec<seconds and t.cuda.mem_get_info()[0]>2**30 and min(parent.ram())>2**30,'resources or duration')
        disk(d)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=b.runtime_identity(),machine=t.cuda.get_device_name(),plan=file_sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4440,shared='IDXGIAdapter3 non-local',reserve_mib=72))
    return t,old,log
