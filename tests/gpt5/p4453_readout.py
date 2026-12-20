"""P4453 recovery of unpooled logits by replaying the last READOUT only.
No transformer blocks, generation, editing, registration, uploads or official receipts.
"""
import argparse,ctypes,os,sys,time,traceback
from datetime import datetime
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1',CUDA_CACHE_DISABLE='1')
import numpy as np
import p4453_ledger as alg
import p4443_restore as archive
from p4443_restore import BASE,ROOT,file_sha,read,save,need,digest,check_write,Client,freeze
from deploy.test_archive_client import validate_plan,runtime_identity
from shared.dist_protocol.mechanism_trace import GpuLease

HERE=Path(__file__).resolve().parent
ROOT53=BASE/'p4453'
OUT=ROOT53/'readout'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
DEST=OUT/'local'
SRC=BASE/'routine-work/run-ha0p98yt'
MDL=ROOT/'models/hf/Qwen3-14B'
RAW=DEST/'last_readout.npz'
CODE=[Path(__file__).resolve(),Path(alg.__file__).resolve(),Path(archive.__file__).resolve(),
      HERE/'p4440_order.py',ROOT/'shared/dist_protocol/mechanism_trace.py']
SCOPE='Archive skipped by user request. Local, exposed Qwen3-14B snapshots. Last readout only, no new prompts, registration or weight edit.'
RULE=('After P4453 raw top-two check. Directly recover 48 individual colour logits on the same 248 saved final answer residuals. '
      'Only archived BF16 Qwen3 model.norm and lm_head on CUDA at source batch sizes. No transformer rerun. '
      'Require exact bit matches for 11 pooled scores, both full top IDs and logits, and logsumexp, all 248, before analysis. '
      'Verify the source and consumed original BF16 shard hashes. Pilot 48 first, then 200. '
      'For each condition independently, distinct 7 primary descriptive, pilot+distinct and all 20 secondary. '
      'Over all raw colour token pairs and item pairs, maximum alternating difference divided by 8 bounds the uniform logit '
      'error of noun+role+prompt offset, also matched noun lengths. Nonzero excludes exact equality only. '
      'Post-selected same-length contrasts red 1151 minus white 5782: McIntosh apple vs Albion strawberry; '
      'watermelon vs longan as second development example. All four conditions. '
      'Separate common RMS, varying RMS, and numeric residual. Fixed common scale = mean of four inverse RMS. '
      'Full coordinate and layer increments are accounting only. No causality, edit, storage, or independent claims. '
      'One CUDA model, require 5 GiB free dedicated, 6 GiB free physical and commit, 512 MiB disk, 600s.')
def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def protocol():
    src=read(ROOT53/'plan.json')
    need(digest(src)=='38183b483eee1df38244bd089df040f02bf4b3a6a80e45d57f2981f5930a7b76','source plan')
    need(file_sha(ROOT53/'local/index.json')=='89ccb1055d7dec078d9d9aff08f28748da61ea4077f7cbf71ea714f02524817d'
         and file_sha(ROOT53/'tokens/local/index.json')=='7fcc6d93b0e0d5a2838a527b69d77116eb693b20820d99099dd4df9fe81818f6',
         'source calculations')
    scripts={f.name:file_sha(f) for f in CODE}
    p={k:src[k] for k in ('schema','kind','domains','family_ids','acquisition','dataset')}
    p.update(title='P4453 复原未合并的颜色词元分数与末层读出账本',
        objective='在相同保存输入上核对加法反例与归一化的贡献。',principle='只复算末层读出，核对前两名和色组后分解原生坐标。',
        hypothesis='同长物名的词元交互在共同归一化尺度下仍存在。',alternatives='归一化、数值舍入、词形混合或缺失分数。',
        criteria=RULE,analysis=dict(method_version='p4453-final-recovery-v1',code_sha256=digest(scripts),
        scoring_sha256=digest(RULE),required_artifact_roles=['native_field','case_results'],
        selection=dict(scope=SCOPE,scripts=scripts,runtime=digest(runtime_identity()),parent=digest(src),
            source=src['analysis']['selection']['source'],ledger_pairs=[[9,17],[0,6]],tokens=[1151,5782])))
    need(validate_plan(p)[0]==validate_plan(src)[0],'different acquisition')
    return p


def check_inputs(chosen):
    p=protocol()
    pf=read(PF)
    need(p==read(PLAN) and digest(p)==pf['plan_sha256'] and chosen==pf['preflight_id'] and
         validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running')
                 for m in pf['matches']),'duplicate')
    src,_,spec,meta=archive.inventory('p4440')
    need(src==SRC and spec==read(src/archive.MANIFEST) and meta==read(archive.OUT/'p4440-inventory.json')
         and file_sha(archive.OUT/'p4440-inventory.json')=='ea802e628edca0c597ce6e79900a1cf35d6d20550078e2db7ed0b4a814429cd1',
         'P4440 metadata')
    need(file_sha(ROOT53/'local/conclusion.json')==read(ROOT53/'local/index.json')['files']['conclusion.json'],
         'P4453 evidence')
    q=read(SRC/'questions.json')
    need(q['snapshot']['model_snapshot']==p['acquisition']['model_snapshot'] and
         q['snapshot']['tokenizer_sha256']==p['acquisition']['tokenizer_sha256'],'model identity')
    for f in ['model.safetensors.index.json','config.json','tokenizer.json']:
        need(file_sha(MDL/f)==q['snapshot']['hashes'][f],'identity '+f)
    index=read(MDL/'model.safetensors.index.json')['weight_map']
    need(index['model.norm.weight']==index['lm_head.weight']=='model-00008-of-00008.safetensors','unexpected sharding')
    cfg=read(MDL/'config.json')
    need(cfg['model_type']=='qwen3' and cfg['rms_norm_eps']==1e-6 and not cfg['tie_word_embeddings'],'model')
    return q


def states():
    for start in range(0,41,8):
        values=[]
        for name,n in [('pilot',48),('panel',200)]:
            with np.load(SRC/f'{name}_states_{start:02d}.npz',allow_pickle=False) as z:
                a=z['states']
                need(a.shape==(min(41-start,8),n,4,5120) and a.dtype==np.uint16,'state format')
                values.append(a[:,:,-1].copy())
        yield np.concatenate(values,axis=1)


def ram():
    class Status(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint32),('pct',ctypes.c_uint32)]+[(k,ctypes.c_uint64) for k in
             ('total','free','total_commit','commit','va','va_free','av')]
    m=Status()
    m.size=ctypes.sizeof(m)
    need(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)),'memory status')
    return int(m.free),int(m.commit)


def replay(q,start):
    os.environ['AI2050_TEST_WORK_DIR']=str(DEST)
    import torch as t
    from safetensors import safe_open
    import p4440_order as old
    from tokenizers import Tokenizer
    import psutil
    proc=psutil.Process()
    def progress(n,msg):
        check_write(DEST,128*2**20)
        elapsed=time.monotonic()-start
        need(elapsed<=600,'execution budget')
        g=t.cuda.mem_get_info()[0]/2**20
        rss=proc.memory_info()
        line=(f'{now()} {msg} {n}/248 elapsed={elapsed:.1f}s ETA={elapsed*(248-n)/n if n else None} '
              f'free_MiB={g:.0f} allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} '
              f'peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} shared_MiB={old.shared()} '
              f'peak_rss_MiB={rss.peak_wset/2**20:.1f}')
        with (DEST/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
        print(line,flush=True)
    need(t.cuda.is_available() and t.cuda.is_bf16_supported(),'CUDA BF16 required')
    free=ram()
    need(min(free)>6*2**30 and t.cuda.mem_get_info()[0]>5*2**30,'resource floor')
    progress(0,'identity')
    name='model-00008-of-00008.safetensors'
    need(file_sha(MDL/name)==q['snapshot']['hashes'][name],'shard drift')
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    need([tok.decode([n]) for n in (1151,5782)]==['red','white'],'token labels')
    choices=q['design']['choices']
    ids=[i for group in choices for i in group]
    need(len(ids)==len(set(ids))==48,'colour token coverage')
    meta=dict(source=read(SRC/'questions.json')['snapshot'],environment=runtime_identity(),scope=SCOPE,run_id=None,
              started=now(),gpu=t.cuda.get_device_name(),ram_and_commit_free=list(free),batch_sizes=[48,64,64,64,8],
              placement={'model.norm.weight':'cuda:0','lm_head.weight':'cuda:0','blocks':'none'},
              input='P4440 BF16 answer residual states[40], no KV or positional changes, no sampling',
              labels={str(n):tok.decode([n]) for n in ids},plan=file_sha(PLAN),preflight=file_sha(PF))
    save(DEST/'reproducibility.json',meta)
    with safe_open(MDL/name,framework='pt',device='cpu') as f:
        gamma=f.get_tensor('model.norm.weight').cuda()
        head=f.get_tensor('lm_head.weight').cuda()
    need(gamma.dtype==head.dtype==t.bfloat16 and gamma.shape==(5120,) and head.shape[1]==5120,'weights')
    with np.load(SRC/'scores.npz',allow_pickle=False) as z:old_scores=z['scores']
    final=[]
    for name in ['pilot','panel']:
        with np.load(SRC/(name+'_states_40.npz'),allow_pickle=False) as z:
            final.append(z['states'][0,:,-1].copy())
    x=t.from_numpy(np.concatenate(final)).view(t.bfloat16).cuda()
    progress(0,'loaded')
    collected=[]
    check=[]
    normalized=[]
    for offset,n in [(0,48),(48,64),(112,64),(176,64),(240,8)]:
        h=x[offset:offset+n].float()
        norm=gamma*(h*t.rsqrt(h.pow(2).mean(-1,keepdim=True)+1e-6)).to(t.bfloat16)
        y=t.nn.functional.linear(norm,head).float()
        g=t.stack([t.logsumexp(y[:,c],1) for c in choices],1)
        v,i=y.topk(2,1)
        compact=t.cat((g,i,v,t.logsumexp(y,1,keepdim=True)),1).cpu().numpy()
        baseline=old_scores[offset:offset+n]
        if not np.array_equal(compact.view(np.uint32),baseline.view(np.uint32)):
            np.savez_compressed(DEST/'mismatch.npz',offset=offset,observed=compact,reference=baseline)
            raise ValueError('BF16 readout mismatch, no downstream claims')
        collected.append(y[:,ids].cpu().numpy())
        normalized.append(norm.float().cpu().numpy())
        check.append(compact)
        progress(offset+n,'bitmatch')
    np.savez_compressed(RAW,ids=np.array(ids),logits=np.concatenate(collected),observed=np.concatenate(check),
        gamma=gamma.float().cpu().numpy(),two_rows=head[[1151,5782]].float().cpu().numpy(),
        normalized=np.concatenate(normalized))
    progress(248,'saved')


def account(q):
    with np.load(RAW,allow_pickle=False) as z, np.load(SRC/'scores.npz',allow_pickle=False) as orig:
        need(np.array_equal(z['observed'].view(np.uint32),orig['scores'].view(np.uint32)),'compact readback')
        gamma,w,normalized=z['gamma'],z['two_rows'],z['normalized']
        ids=z['ids'].tolist()
        y=z['logits'].astype(np.float64)
    need(ids==[t for group in q['design']['choices'] for t in group] and y.shape==(248,48)
         and np.isfinite(y).all(),'logit record')
    rows={p['case_id']:i for i,p in enumerate(q['cases'])}
    conditions=read(ROOT53/'local/conclusion.json')['conditions']
    hidden=np.concatenate(list(states()))
    selected=[ids.index(t) for t in (1151,5782)]
    h=(hidden[-1].astype(np.uint32)<<16).view(np.float32)
    need(len(rows)==len(h)==248,'coverage')
    bank={}
    out={}
    for key,cond in conditions.items():
        pairs=cond['pairs']
        tests={}
        for tag in ('distinct','core','all'):
            subset=[pairs[i] for i in cond['panels'][tag]['items']]
            tests[tag]={mode:alg.compare(rows,y,ids,subset,mode=='equal') for mode in ('any','equal')}
        examples={}
        for one,two in ((9,17),(0,6)):
            tag=f'{one}_{two}'
            batch=[rows[k] for i in (one,two) for k in pairs[i]['rows']]
            need(pairs[one]['length']==pairs[two]['length'],'length')
            x=(hidden[:,batch].astype(np.uint32)<<16).view(np.float32)
            outputs=y[batch][:,selected]
            info,path=alg.ledger(x,gamma,w,outputs,1e-6)
            direct=normalized[batch].astype(float)@w.astype(float).T
            signs=np.array([1.,-1.,-1.,1.])
            info['gemm_remainder']=float(signs@((outputs-direct)@np.array([1.,-1.])))
            info['norm_remainder']=info['numerical_remainder']-info['gemm_remainder']
            examples[tag]=info
            bank[key+'_'+tag]=path
        out[key]=dict(contrasts=tests,examples=examples)
    return dict(scope=SCOPE,criteria=RULE,conditions=out,bitwise_rows=len(rows)),bank


def verify(q):
    idx=read(DEST/'index.json')
    need(idx['state']=='completed' and inventory()==idx['files'],'archive integrity')
    rep,bank=account(q)
    need(rep==read(DEST/'conclusion.json'),'report')
    with np.load(DEST/'coordinates.npz',allow_pickle=False) as z:
        need(set(z.files)==set(bank) and all(np.array_equal(z[k],bank[k]) for k in z.files),'coordinate ledger')
    print('verified',file_sha(DEST/'index.json'))


def inventory():
    return {f.name:file_sha(f) for f in sorted(DEST.iterdir()) if f.is_file() and f.name!='index.json'}


def execute(q):
    start=time.monotonic()
    need(not DEST.exists(),'existing attempt')
    with GpuLease():
        DEST.mkdir()
        status='failed'
        try:
            import torch
            with torch.inference_mode():replay(q,start)
            torch.cuda.empty_cache()
            report,bank=account(q)
            np.savez_compressed(DEST/'coordinates.npz',**bank)
            save(DEST/'conclusion.json',report)
            need(read(DEST/'conclusion.json')==report and read(PLAN)==protocol(),'drift')
            status='completed'
        except BaseException as e:
            if isinstance(e,(KeyboardInterrupt,TimeoutError)):status='interrupted'
            save(DEST/'error.json',dict(trace=traceback.format_exc()))
            raise
        finally:
            save(DEST/'index.json',dict(scope=SCOPE,state=status,run_id=None,ended=now(),
                elapsed=time.monotonic()-start,files=inventory()))
    verify(q)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','local','verify'])
    parser.add_argument('--token-file',type=Path)
    parser.add_argument('--preflight-id')
    arg=parser.parse_args()
    check_write(OUT,512*2**20)
    if arg.action=='check':
        OUT.mkdir(exist_ok=True)
        need(not PF.exists(),'review existing')
        p=protocol()
        freeze(PLAN,p)
        pf=Client(token_file=arg.token_file).preflight(p)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons']) & {'same_acquisition_key','same_analysis_key'}:
                print(m['run_id'],m['title'],m['reasons'])
    elif arg.action=='local':
        execute(check_inputs(arg.preflight_id))
    else:
        verify(check_inputs(read(PF)['preflight_id']))
