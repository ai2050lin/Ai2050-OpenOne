"""Local-only P4488 protocol, same signed receipts, lease and storage policy as P4487."""
import p4487_common as hist,p4487_field as field,p4487_forecast as forecast,p4487_native as native,p4487_transfer as transfer
from p4487_common import *
BASE=hist.BASE.parent/'p4488'
REF='39232d4a3c282b99aecd7574912464fdb73da1cd727d3365ac8343756c9b193a'
BUDGET=192*2**20
EXTRA=['p4487_field.py','p4487_forecast.py','p4487_native.py','p4487_transfer.py','p4487_final.py','p4487_verify.py','p4488_common.py']
def protocol(entry,tag,title,hyp,method,rule,settings,extra=(),gpu=False):
    q=getgrid();q=dict(q,cases=both(q))
    plan,q,s=pair.init(entry,tag,title,hyp,method,rule,q,dict(source87=REF,budget_mib=192,**settings),hist.SCRIPT+EXTRA+list(extra),gpu,range(41),
           'NP single record, name span and last position B28/H6 B30/H5 B31..33 and next-token scores')
    key='p4488-'+tag;plan['title']=plan['title'].replace('P4486','P4488')
    plan['analysis']['method_version']=key+'-v1'
    plan['dataset'].update(id=key,exposure='Reanalysis and new interventions on P4487. No new holdout. 47 development genera, separate 85 in disjoint families, two exposed wordings.')
    plan.update(objective='物名经注意力和末段原生乘积影响颜色的单题机制和跨名身份。',alternatives='同属先验、词形、末词、幅度、问法、四题运算泄漏、其他路径。')
    validate_plan(plan);return plan,q,s
def parent_check():
    need(file_sha(hist.BASE/'complete.json')==REF,'P4487')
    for mod in [field,forecast,native,transfer]:
        need(file_sha(mod.D/'index.json')==read(hist.BASE/'complete.json')['stages'][mod.ROOT.name]['index'] and
            src.inventory(mod.D)==read(mod.D/'index.json')['files'],'inputs')
    hist.parent_check()
def panels():
    yield 'card',slice(DEV,DEV+HOLD)
    yield 'profile',slice(DEV+HOLD,TOTAL)
def fam(q):return np.array([u['family'] for u in q['cases'][DEV:DEV+HOLD:8]])
def flat(x):return x.reshape(HOLD//8,-1)
def align(x,y,f):return flow.alignment(flat(x),flat(y),f)
def fitstat(y,g,s,f):return flow.prev.test_forecast(flat(y),flat(g),flat(s),f)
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
        receipt=file_sha(d.parent/'preflight.json'),seed=4440,shared='IDXGIAdapter3 non-local',reserve_mib=192))
    return t,old,log
