"""Reuse exact second vocabularies, then collect only missing, gated natural-colon continuations."""
from contextlib import redirect_stdout
from functools import partial
import os,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from neutral_colon_second import D,CACHE,CONT,SURVEY,ROOT,RULE,checked_dir,read,rows,write_rows,save,file_sha,digest
from b29_cache_native import chunks,bits
from b29_cache_review import bf16,logprob
from neutral_colon_score import outcome,CATEGORIES
from real_object_color_material import COLORS

def measure(q,data,tok,choices):
    logits=bf16(data);lp=logprob(logits);tid=int(logits.argmax());v=float(logits[tid]);logits[tid]=-np.inf;next_id=int(logits.argmax());v2=float(logits[next_id])
    w=tok.decode([tid],skip_special_tokens=False)
    groups=[float(np.exp(lp[ix]).sum()) for ix in choices]
    return dict(top=tid,word=w,winner=v,runner=next_id,runner_word=tok.decode([next_id],skip_special_tokens=False),runner_logit=v2,tied=v==v2,colour_mass=groups,
                actual_class=outcome(tid,w,choices))
def record(q,arr,m,tok,choices,info):
    z=measure(q,arr,tok,choices);actual=z.pop('actual_class');m.update(source=info,measured=True,actual_class=actual,actual=CATEGORIES[actual],second=z)
    photo=np.asarray(q['reference']);m['reference_unique']=int(photo.argmax()) if (photo==photo.max()).sum()==1 else None
    m['matches_reference']=bool(actual==m['reference_unique']) if actual<11 and m['reference_unique'] is not None else None
def sweep(engine,qs,second,label):
    from long_color_binding import progress
    pack=chunks(engine,qs,second);tic=time.monotonic()
    for b in range(40):
        with engine.block(b) as l:
            for c in pack:
                x=c['x']['native'].cuda();q,k,v=engine.qkv(l,x,engine.rope(x,c['pos']))
                z=engine.attention(l,q,k,v,c['mask'])
                c['x']['native']=engine.residual(l,x,z).cpu()
        if b in (0,9,19,29,39):progress(label,b+1,40,tic,engine)
    return [bits(engine.t,engine.logits(c['x']['native'][:,-1].cuda())[:c['n']]) for c in pack]
def run():
    cfg=read(D/'protocol.json');fields=read(D/'frame.json')
    assert read(D/'registration.json')['state']=='running' and file_sha(D/'questions.jsonl')==cfg['dataset']['content_sha256']
    assert all(file_sha(Path(__file__).with_name(n))==v for n,v in cfg['analysis']['selection']['versions'].items())
    checked_dir(D,1200*2**20,operation='读取或采集自然首冒号后的词表')
    scratch=checked_dir(D/'tmp',100*2**20,operation='本机临时目录')
    for k,n in [('TEMP',''),('TMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    from transformers import AutoTokenizer
    from long_color_binding import MODEL
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    assert tok.encode(':',add_special_tokens=False)==[25]
    choices=read(SURVEY/'protocol.json')['analysis']['selection']['choices']
    questions=rows(D/'questions.jsonl');records={q['case_id']:dict(q,measured=False,second=None,reason='') for q in questions};raw={};first_fields={};missing=[]
    cache={r['prompt']:r for r in rows(CACHE/'case_results.jsonl') if r['frame']==0}
    answers={(r['case_id'],r['first']):r for r in rows(CONT/'branches.jsonl')}
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Checking',len(questions),'previous natural first tokens before a second step.',flush=True)
        for q in questions:
            k=q['case_id'];r=records[k];assert q['input_ids']==tok.encode(q['prompt'],add_special_tokens=False)
            c=cache.get(q['prompt'])
            r['continued_text']=None;r['ended']=None;r['reason_for_no_long_answer']='本次终点是第二 token，这道自然原题没有匹配的较长续文'
            if c and c['first']==25 and c['input_ids']==q['input_ids']:
                with np.load(CACHE/c['source_file']) as z:
                    j=c['source_row'];assert z['ids'][j]==c['case_id'];arr=z['native'][j]
                record(q,arr,r,tok,choices,'Phase 3557 归档无损词表');raw[k]=arr
                assert r['second']['top']==c['metrics']['native']['top']
                branch=answers.get((c['case_id'],25))
                if branch:
                    assert branch['ids'][:2]==[25,r['second']['top']]
                    r.update(continued_text=branch['text'],ended=branch['ended'],reason_for_no_long_answer='' if branch['ended'] else '32 步上限，之后的补充未知')
            else:missing.append(q)
        new=0
        if missing and fields['acquire_if_missing']:
            from kv_bf_q14 import Engine
            from long_color_binding import checked_model_snapshot
            from shared.dist_protocol.mechanism_trace import GpuLease
            from safetensors import safe_open
            import torch as t
            checked_model_snapshot()
            with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
                m=Engine()
                try:
                    print('Reused',len(raw),'full distributions. Calibrating',len(missing),'remaining in native CUDA.',flush=True)
                    first=np.concatenate(sweep(m,missing,False,'verify natural colon'))
                    eligible=[]
                    for q,z in zip(missing,first,strict=True):
                        k=q['case_id'];r=records[k];zf=bf16(z)
                        sc=[float(np.logaddexp.reduce(zf[ix].astype(np.float64))) for ix in choices]
                        err=float(np.max(np.abs(np.subtract(sc,q['first_scores']))));top=int(zf.argmax())
                        r['first_calibration']=dict(top=top,word=tok.decode([top]),max_error=err,ok=top==25 and err<=.25,scores=sc)
                        first_fields[k]=z
                        if r['first_calibration']['ok']:eligible.append(q)
                        else:r['reason']='12×64 原生首词或十一色分数未通过冻结校准'
                    if eligible:
                        zz=sweep(m,eligible,True,'measure true second-step whole vocabulary')
                        for q,arr in zip(eligible,np.concatenate(zz),strict=True):
                            k=q['case_id'];record(q,arr,records[k],tok,choices,'本轮本地 CUDA 原生 BF16');raw[k]=arr;new+=1
                finally:m.close()
        elif missing:
            for q in missing:records[q['case_id']]['reason']='独立家族容量不足，按冻结规则未启动 GPU；缺第二步完整词表'
        files=[]
        for prefix,table in [('second',raw),('first',first_fields)]:
            ids=sorted(table,key=lambda s:next(i for i,q in enumerate(questions) if q['case_id']==s))
            for i in range(0,len(ids),24):
                kk=ids[i:i+24];fn=prefix+'-'+str(i).zfill(3)+'.npz'
                np.savez_compressed(D/fn,ids=kk,logits=np.stack([table[k] for k in kk]));files.append(fn)
                for j,k in enumerate(kk):records[k][prefix+'_field']=dict(file=fn,row=j)
        write_rows(D/'case_results.jsonl',records.values())
        save(D/'capture.json',dict(files=files,new_second=new,reused_second=len(raw)-new,missing_second=len(questions)-len(raw),first_replays=len(first_fields),
             exact_id=25,token_forms={f:tok.encode(f,add_special_tokens=False) for f in (':',' :','：',' ：')},choices=choices,precision='uint16 native BF16 raw full vocabularies',run=read(D/'registration.json')['id']))
        print('Completed. Native second fields',len(raw),'new',new,'methods unchanged.',flush=True)
