"""P4487. Same local receipt, lease and index protocol as P4466, with storage in MiB."""
import os,time,traceback,re
from contextlib import nullcontext,ExitStack
from shared.dist_protocol.mechanism_trace import GpuLease
import p4486_pair as pair,p4486_tangent as tan,p4486_effect as eff,p4486_context as ctx,p4486_risk as risk
from p4486_pair import *
BASE=pair.BASE.parent/'p4487'
REF='7ce10d1367f53909a9114405d2cab921d117d0ec9db6077c4dbb86a21048fd94'
BUDGET=384*2**20
SCRIPT=['p4486_pair.py','p4486_tangent.py','p4486_effect.py','p4486_risk.py','p4486_context.py','p4487_common.py']
DEV=376;HOLD=680;PILOT=64;TOTAL=DEV+2*HOLD
BOUNDS=[0,8,15,24,28]
BLOCKS=[31,32,33,34,35,36]
def study(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,boundary='Name and first common position after part, terminal B31..36'):
    plan,q,s=pair.init(entry,tag,title,hyp,method,rule,q,dict(source=REF,budget_mib=384,**s),SCRIPT+list(extra),gpu,range(41),boundary)
    key='p4487-'+tag;plan['title']=plan['title'].replace('P4486','P4487')
    plan['dataset'].update(id=key,exposure='P4478 and P4486 known. First 47 genera development, separate 85 in disjoint families. A new wording only when stated. Not new species.')
    plan['analysis']['method_version']=key+'-v1'
    plan.update(objective='从物名与部位前缀预报后段门控乘积系数并核验原生单元的因果贡献。',alternatives='词形、长度、强激活、普遍扰动、外来部位主效应、先前已有交互。')
    validate_plan(plan);return plan,q,s
def parent_check():
    need(file_sha(pair.BASE/'audit.json')==REF,'P4486')
    for mod in [pair,tan,eff,risk,ctx]:
        need(file_sha(mod.D/'index.json')==read(pair.BASE/'audit.json')['stages'][mod.ROOT.name]['index'] and
             src.inventory(mod.D)==read(mod.D/'index.json')['files'],'inputs')
    prev.source(fresh,['questions.json','main_base.npz','main_31.npz','main_address.npz','embeddings.npz']+
          [f'main_hs{l:02d}.npy' for l in BOUNDS+[31,32,33,34,35,36,37,40]])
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
        receipt=file_sha(d.parent/'preflight.json'),seed=4440,shared='IDXGIAdapter3 non-local',reserve_mib=384))
    return t,old,log
def both(q):return q['cases'][:-PILOT]
def getgrid():
    q=pair.build();old=q['cases'][:DEV+HOLD]
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    def new(v,stage):
        front='Plant profile\nSpecies name:\n';part='\nPlant part:\n'
        tail='\nWhat color is this part usually? Give one English color word.\nThe answer is "'
        name=v['noun'];field=v['field'];text=front+name+part+field+tail
        e=tok.encode(text,add_special_tokens=False)
        def span(beg,w):
            st=[i for i,(l,r) in enumerate(e.offsets) if l<beg+len(w) and r>beg]
            need(tok.decode([e.ids[a] for a in st]).strip()==w,'span')
            return st
        n=span(len(front),name);p=span(len(front+name+part),field)
        need(len(p)==1 and n[-1]<p[0] and len(e.ids)<=64 and tok.decode(e.ids)==text
            and not set(re.findall('[a-z]+',text.lower()))&set(HUES),'name or leak')
        return dict(v,stage=stage,case_id='profile.'+v['case_id'],ids=e.ids,text=text,
              spans=dict(N=n,P=p),pos=[n[-1],p[-1],p[-1]+1,len(e.ids)-1],order='NP')
    rows=old+[new(v,'main') for v in old[DEV:]]+[new(v,'pilot') for v in old[:PILOT]]
    need(len(set(v['text'] for v in rows))==len(rows) and len(rows)==TOTAL+PILOT,'size')
    for i,v in enumerate(rows):
        u=rows[i^4];j=v['pos'][1]
        need(v['noun']==u['noun'] and v['field']!=u['field'] and v['pos']==u['pos'] and
          v['ids'][:j]==u['ids'][:j] and v['ids'][j+1:]==u['ids'][j+1:] and v['ids'][j]!=u['ids'][j],'causal')
    need(not set(v['family'] for v in old[:DEV])&set(v['family'] for v in old[DEV:]),'split')
    return dict(q,cases=rows)
def gate(raw,q):
    ok=b.color(raw,q)>=0
    v=ok.reshape(-1,2,2,2).mean((0,2))
    return dict(mean=float(ok.mean()),cells=v.tolist(),passed=bool(ok.mean()>=.65 and v.min()>=.55))
def getfam(q):return np.array([u['family'] for u in both(q)[DEV:DEV+HOLD:8]])
def cross(y):
    z=y.reshape(-1,2,2,2,*y.shape[1:])
    return (z[:,0,0]-z[:,0,1])-(z[:,1,0]-z[:,1,1])
def checkmod(mod,ref):
    need(file_sha(mod.D/'index.json')==ref,'parent')
    b.prior(mod)
