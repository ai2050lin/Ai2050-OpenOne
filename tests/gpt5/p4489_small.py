"""Post-capture passes. Local launcher with a 72 MiB stage budget and unchanged 20 GiB policy."""
from p4489_common import *
import p4489_span as span
BUDGET=72*2**20
def protocol(entry,tag,title,hyp,method,rule,settings,extra=(),gpu=False):
    q=getgrid();q=dict(q,cases=both(q))
    plan,q,s=pair.init(entry,tag,title,hyp,method,rule,q,dict(parent88=REF,budget_mib=72,**settings),
          hist.SCRIPT+EX+['p4489_span.py','p4489_small.py']+list(extra),gpu,range(41),'Name spans through B28/H6 and B30/H5 V rows, terminal head and color')
    key='p4489-'+tag;plan['title']=plan['title'].replace('P4486','P4489')
    plan['analysis']['method_version']=key+'-v1'
    plan['dataset'].update(id=key,exposure='Same exposed P4488 set. 47 dev genera and 85 separate genera in disjoint families in two exposed forms. No new blind species.')
    plan.update(objective='物名各词片如何写入两组 V 参数行，经 O 列影响颜色。单题和同属个体差同时验收。',alternatives='词形与长度、主效应、残差幅度、强列、邻近行、共同部位、读出放大。')
    validate_plan(plan);return plan,q,s
def cpu_log(d):
    start=time.monotonic()
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=f'{parent.now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None}'
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        need(sec<900 and min(parent.ram())>2**30,'time/memory')
        disk(d)
    return log
def disk(path):return check_write(path,BUDGET)
def launch(root,design,compute,score,prior,gpu):
    args=src.arguments();disk(root);d=root/'local';plan,q,s=design()
    if args.action=='check':return b.host.preflight(plan,root,args.token_file)
    b.host.reviewed(plan,root,args.preflight_id if args.action=='local' else read(root/'preflight.json')['preflight_id'])
    prior()
    if args.action=='local':
        with (GpuLease() if gpu else nullcontext()):
            d.mkdir()
            os.environ.update(AI2050_TEST_WORK_DIR=str(d),CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
            ix=dict(state='failed',start=parent.now(),run_id=None,scope=plan['criteria'])
            try:
                save(d/'selection.json',s);compute(q,s)
                b.host.write(d,*score(q,s,True),first=True);need(plan==design()[0],'drift')
                ix['state']='completed'
            except BaseException:
                ix.update(error=traceback.format_exc());raise
            finally:
                ix.update(end=parent.now(),files=src.inventory(d));save(d/'index.json',ix)
    need(read(d/'index.json')['state']=='completed' and read(d/'index.json')['files']==src.inventory(d),'result')
    if args.action=='verify':b.host.write(d,*score(q,s,False),first=False)
    print('verified',file_sha(d/'index.json'))
def runner(d,seconds=2700):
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
    save(d/'runtime.json',dict(runtime=b.runtime_identity(),machine=t.cuda.get_device_name(),plan=file_sha(d.parent/'plan.json'),
        receipt=file_sha(d.parent/'preflight.json'),seed=4440,shared='IDXGIAdapter3 non-local',reserve_mib=72))
    return t,old,log
