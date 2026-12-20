"""P4508. Local execution of the frozen P4507 design. No network or archive."""
from p4507_base import *
import p4507_probe as probe, p4507_predict as predict, p4507_identity as identity
import p4507_verify as verify, p4507_capture as capture
import argparse
from pathlib import Path
OUT=BASE.parent/'p4508'
STAGES=(probe,predict,identity)
CHECKS='27dac7cba548a7cd1d2ac97e14034e7e87c46da149c778361cafc789fb653b1f'
SCOPE='本次在 P4507 待确认后收到“跳过中心归档，继续完成以上任务”。仅本轮按跳过中心流程离线执行。无中心查重、运行或归档回执。'
def bind():
    # Keep the prepared estimators, source identities and input selection unchanged.
    # Only substitute the stage destinations and the local GPU log entry.
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
    check=BASE/'engineering'/'checks.json'
    need(file_sha(check)==CHECKS,'engineering checks')
    j=read(check)
    need(all(file_sha(HERE/k)==v for k,v in j['scripts'].items()),'estimator drift')
    need(j['plan']==file_sha(check.parent/'proposed.json') and j['inputs']==REF07,'proposal')
    budget07(OUT);OUT.mkdir(exist_ok=True)
    for m in STAGES:
        m.ROOT=OUT/m.ROOT.name
        m.D=m.ROOT/'local'
    capture.runner07=gpu_entry
def protocol(m):
    plan,q,s=m.design()
    validate_plan(plan)
    if m is probe:
        need(plan==read(BASE/'engineering'/'proposed.json'),'prior frozen proposal')
    record=dict(phase=4508,exception=SCOPE,plan=digest(plan),reference=REF07,receipt=None,
                run_id=None,offline=True,runner=file_sha(Path(__file__)),engineering=CHECKS)
    return plan,q,s,record
def execute(m):
    plan,q,s,record=protocol(m)
    root=m.ROOT;d=m.D
    need(root.parent==OUT and not d.exists(),'occupied output')
    root.mkdir(exist_ok=True)
    b.host.freeze(root/'offline_plan.json',plan)
    b.host.freeze(root/'local_scope.json',record)
    need(read(root/'offline_plan.json')==plan and read(root/'local_scope.json')==record,'freeze')
    print(parent.now(),root.name,'verify inputs',digest(plan),flush=True)
    m.prior()
    with (GpuLease() if m is probe else nullcontext()):
        d.mkdir()
        os.environ.update(AI2050_TEST_WORK_DIR=str(d))
        ix=dict(state='failed',start=parent.now(),scope=plan['criteria'],**record)
        try:
            save(d/'selection.json',s);m.run(q,s)
            b.host.write(d,*m.score(q,s,True),first=True)
            need(plan==m.design()[0],'drift')
            ix['state']='completed'
        except BaseException:
            ix['error']=traceback.format_exc();raise
        finally:
            ix.update(end=parent.now(),files=src.inventory(d));save(d/'index.json',ix)
    check07(m,file_sha(d/'index.json'))
    print(parent.now(),root.name,'completed',file_sha(d/'index.json'),flush=True)
def gpu_entry(d,seconds=2700):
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
        budget07(d)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=b.runtime_identity(),machine=t.cuda.get_device_name(),plan=file_sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4440,shared='IDXGIAdapter3 non-local',reserve_mib=1096))
    return t,old,log
def audit_stage(m):
    print(parent.now(),'check',m.ROOT.name,flush=True)
    plan,q,s,rec=protocol(m)
    d=m.D;ix=read(d/'index.json')
    need(read(m.ROOT/'offline_plan.json')==plan and read(m.ROOT/'local_scope.json')==rec,'plan')
    need(not (m.ROOT/'preflight.json').exists() and all(ix[k]==v for k,v in rec.items()),'scope')
    need(s==read(d/'selection.json') and ix['scope']==plan['criteria'],'inputs')
    check07(m,file_sha(d/'index.json'))
    if m is probe:
        v=read(d/'runtime.json')
        need(v['receipt'] is None and v['offline'] and v['plan']==file_sha(m.ROOT/'offline_plan.json') and v['runtime']==b.runtime_identity(),'runtime')
    rep,rows,table=m.score(q,s,False)
    need(rep==read(d/'conclusion.json') and rows==lines(d),'summary')
    for name,data in [('cases.csv',rows),('pairs.csv',table)]:
        need((d/name).is_file(),'table');src.write_csv(d/name,data)
    size=sum(p.stat().st_size for p in m.ROOT.rglob('*') if p.is_file())
    need(size<=(s['field_budget_mib']+s['budget_mib'])*2**20,'budget')
    return dict(start=ix['start'],end=ix['end'],state=ix['state'],index=file_sha(d/'index.json'),plan=digest(plan),bytes=size)
@threadpool_limits.wrap(limits=3)
def audit():
    print(parent.now(),'verify inputs',flush=True);prior07()
    f=verify.fixture
    with f.t.inference_mode():f.test();f.readtest();f.regression()
    z={m.ROOT.name:audit_stage(m) for m in STAGES}
    need(all(z['probe']['end']<=z[k]['start'] for k in ['predict','identity']),'dependency')
    result=dict(script=file_sha(Path(__file__)),prior=REF07,stages=z,checks=dict(intervention=verify.independent(),other=verify.others()),
                bytes=sum(v['bytes'] for v in z.values()))
    path=OUT/'audit.json'
    if not path.exists():save(path,result)
    need(read(path)==result,'drift')
    print(parent.now(),result['checks'],result['bytes'],file_sha(path),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    names={m.ROOT.name:m for m in STAGES}
    p.add_argument('action',choices=[*names,'audit','preview'])
    name=p.parse_args().action;bind()
    if name=='audit':audit()
    elif name=='preview':print(protocol(probe)[3])
    else:execute(names[name])
