"""Shared P4466 entry. Preflight required; never registers local outputs on the server."""
import os,traceback,time,csv
import p4466_keys as k
from p4466_keys import (np,m,r,u,j,c,a,src,host,cap,Path,need,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,HUES,prev,NINE,BASE)
from contextlib import nullcontext
PARENT='9e163cbb4e79badfd8876253cc6a016b95fbb32c723a10a463f14daea6857735'
def data():
    need(file_sha(k.D/'index.json')==PARENT and read(k.D/'index.json')['state']=='completed','keys')
    q=c.prior();s=k.pairs(q)
    need(s==read(k.D/'selection.json'),'pairs')
    return q,s
def prior(mod):
    host.reviewed(mod.design()[0],mod.ROOT,read(mod.PF)['preflight_id'])
    need(read(mod.D/'index.json')['state']=='completed' and
         src.inventory(mod.D)==read(mod.D/'index.json')['files'],'inventory')
def natural():
    k.verify_data()
    prior(k)
def subjects(i):
    return np.arange(i,i+16,2)
def partitions(i,mode):
    T=subjects(i)
    names={'one':[0,1],'two':[0,1,4,5],'eight':list(range(8))}
    B=T[names[mode]]
    return B,B^1
def make(entry,extra,label,hyp,method,rule,key,tag,params,cuda=False):
    q,s=data()
    p=m.base_plan(entry,[Path(__file__),Path(k.__file__),Path(prev.__file__),Path(r.__file__),Path(j.__file__),Path(u.__file__),*extra],
        label,'判别同色同部位的不同物体能否在同一共享矩阵上单独写入。',hyp,method,
        '已见题插值、别名及句式未迁移、前文泄漏、精度、旧选择偏差。',rule,'p4466-'+key,
        2048,q,s,dict(layers=[34,35],readouts=['answer','noun'],targets=['B34/U'+str(x) for x in NINE],boundary=tag),
        dict(parent=PARENT,settings=params))
    p['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),
         precision=('CUDA matrix screen, float64 and BF16' if cuda else 'CPU exact rational and FP64'))
    if cuda:p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def execute(args,root,design,compute,judge,prereq=natural,gpu=False,gib=1):
    check_write(root,gib*2**30)
    d=root/'local'
    plan,q,s=design()
    if args.action=='check':return host.preflight(plan,root,args.token_file)
    host.reviewed(plan,root,args.preflight_id if args.action=='local' else read(root/'preflight.json')['preflight_id'])
    prereq()
    if args.action=='local':
        with (GpuLease() if gpu else nullcontext()):
            d.mkdir()
            os.environ.update(AI2050_TEST_WORK_DIR=str(d),CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=plan['criteria'])
            try:
                save(d/'selection.json',s)
                compute(q,s)
                host.write(d,*judge(q,s,True),first=True)
                need(plan==design()[0],'drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(d))
                save(d/'index.json',idx)
    need(read(d/'index.json')['state']=='completed' and read(d/'index.json')['files']==src.inventory(d),'result')
    if args.action=='verify':host.write(d,*judge(q,s,False),first=False)
    print('verified',file_sha(d/'index.json'))
