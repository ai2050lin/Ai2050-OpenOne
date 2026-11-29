"""Run preregistered calibration before accumulating B20 and late V interventions."""
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
import os
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from object_colour_route_pilot import D, TRAIN, MODEL, ROOT, CAP, checked_dir, digest, file_sha, lines, read, save, write_lines
from object_colour_route_pilot_sweep import BASE, CAL, SCI, EARLY, LATE, BOTH, sweep
from object_colour_route_dose import widen
from full_request_shift_score import by_word, BASIC


def load_inputs(questions):
    old = lines(TRAIN/'questions.jsonl')
    old_result = {q['case_id']:q for q in lines(TRAIN/'native-answers.jsonl')}
    originals={q['case_id']:q for q in old}
    needed={q['case_id'] for q in questions}
    native = {}
    for n,h in read(TRAIN/'native.json')['files'].items():
        assert file_sha(TRAIN/n)==h
        with np.load(TRAIN/n,allow_pickle=False) as z:
            for j, identity in enumerate(z['ids'].tolist()):
                if identity in needed:
                    assert identity not in native
                    native[identity]=np.stack([z[k][j,1].copy() for k in ('before20','write20','after20')])
    for q in questions:
        cid=q['case_id']; v=originals[cid]
        assert v['input_ids']==q['input_ids'] and v['span']==q['span'] and v['request_position']==q['request_position']
    assert set(native)==needed
    baseline={k:v for k,v in by_word(TRAIN).items() if k in needed}
    assert set(old_result)==set(originals) and baseline.keys()==needed
    return old,old_result,native,baseline


def freeze_check():
    p=read(D/'protocol.json');f=read(D/'freeze.json')
    assert read(D/'registration.json')['state']=='running' and digest(p)==read(D/'preflight.json')['plan_sha256']
    assert p['analysis']['selection']['freeze']==file_sha(D/'freeze.json')
    assert f['questions']==file_sha(D/'questions.jsonl') and f['history']==file_sha(D/'history.json')
    assert f['tokenizer']==file_sha(MODEL/'tokenizer.json') and all(file_sha(ROOT/n)==h for n,h in f['scripts'].items())
    return f['sentinels']


def evaluate_calibration(questions, words, chk, traces, baselines, sent):
    rows=[]
    for q in questions:
        cid=q['case_id']; checks=chk[cid]; trace=traces[cid]
        assert all(len(checks[key])==1 for key in ('early_native','early_restore','early_dose'))
        result=dict(exact_vocab=bool(np.array_equal(baselines[cid],words[cid][BASE])),
            early_native=all(checks['early_native']),early_restore=all(checks['early_restore']),early_dose=all(checks['early_dose']),
            native_sentinel=sent.get(cid))
        for arm in CAL:
            v=np.stack(trace[arm]['dose'])
            assert len(checks[arm])==v.shape[0]==40
            result[arm+'_local_gate']=bool(all(checks[arm]) and np.linalg.norm(v[:,0])>0.)
        failed=[k for k,v in result.items() if v is False]
        rows.append(dict(case=cid,checks=result,failed=failed,passed=not failed,
            dose={arm:np.stack(trace[arm]['dose']).tolist() for arm in CAL}))
    return rows


def persist_step(path, wanted, words, traces):
    payload={}
    for i,q in enumerate(wanted):
        cid=q['case_id']
        if cid not in words:continue
        for arm,v in words[cid].items():payload[f'{i}_{arm}_vocab']=v
        for arm,values in traces[cid].items():
            for name,steps in values.items():payload[f'{i}_{arm}_{name}']=np.asarray(steps)
    np.savez_compressed(path,**payload)


def score_text(m, seq, eos):
    done=bool(seq) and seq[-1] in eos
    answer=m.tok.decode(seq[:-1] if done else seq,skip_special_tokens=False)
    reported=None
    for i in range(1,len(seq)+1):
        text=m.tok.decode(seq[:i],skip_special_tokens=True).strip().casefold()
        if text in BASIC:
            reported=i
            break
    return dict(tokens=seq,output=answer,eos=done,first_basic=reported,exact_basic=answer.strip().casefold() in BASIC)


def score_vocab(m,words,questions):
    result={}
    palette={q[key] for q in questions for key in ('expected','donor_colour')}
    ids={}
    for c in palette:
        forms=[c,c.title()]
        if c in ('gray','grey'): forms+=['grey','Grey','gray','Gray']
        seq=[m.tok.encode(f,add_special_tokens=False) for f in forms]
        assert all(len(s)==1 for s in seq)
        ids[c]=sorted({s[0] for s in seq})
    for q in questions:
        cid=q['case_id'];scores={}
        for arm,value in words[cid].items():
            z=widen(value).astype(float);i=int(z.argmax());total=float(logsumexp(z))
            margin=float(logsumexp(z[ids[q['expected']]])-logsumexp(z[ids[q['donor_colour']]]))
            scores[arm]=dict(first=i,text=m.tok.decode([i]),logit=float(z[i]),probability=float(np.exp(z[i]-total)),margin=margin)
        result[cid]=scores
    return result


def execute(m, questions, sentinels, old, original, states, baselines):
    wanted={q['case_id']:q for q in questions}
    eos=set(read(TRAIN/'native.json')['eos'])
    histories0={k:{cid:[] for cid in original} for k in CAL}
    donors={q['case_id']:m.t.as_tensor(widen(states[q['donor']][1]),device='cuda',dtype=m.t.bfloat16) for q in questions}
    calibration, checks, traces=sweep(m,old,wanted,histories0,0,CAL,donors,states,calibration=True)
    persist_step(D/'calibration-fields.npz', questions, calibration, traces)
    references={BASE:{k:v['generated_ids'] for k,v in original.items()}}
    actual={cid:[int(widen(calibration[cid][BASE]).argmax())] for cid in sentinels}
    for j in range(1,max(map(lambda c:len(references[BASE][c]),sentinels))):
        active={cid:wanted[cid] for cid in sentinels if j<len(references[BASE][cid])}
        v,_,_=sweep(m,old,active,references,j,(BASE,),donors,states,sentinel=True)
        for cid in active:actual[cid].append(int(widen(v[cid][BASE]).argmax()))
    ss={cid:references[BASE][cid]==seq for cid,seq in actual.items()}
    rows=evaluate_calibration(questions,calibration,checks,traces,baselines,ss)
    gate=all(x['passed'] for x in rows)
    save(D/'calibration.json',dict(passed=gate,cases=rows,sentinels=[dict(case=c,actual=actual[c],original=references[BASE][c],passed=ss[c]) for c in sentinels]))
    print('Calibration',sum(x['passed'] for x in rows),'/',len(rows),'sentinels',sum(ss.values()),'/',len(ss),flush=True)
    word_scores=score_vocab(m,{cid:{BASE:z[BASE]} for cid,z in calibration.items()},questions)
    generation=None;step_failures=[];files=['calibration-fields.npz'];accumulated=0
    if gate:
        histories={arm:{cid:([] if cid in wanted else v['generated_ids'][:]) for cid,v in original.items()} for arm in SCI}
        for step in range(CAP):
            if step and all(histories[arm][c] and histories[arm][c][-1] in eos for arm in SCI for c in wanted):break
            v,chk,raw=sweep(m,old,wanted,histories,step,SCI,donors,states)
            accumulated+=1
            file=f'factorial-step-{step:02d}.npz';persist_step(D/file,questions,v,raw);files.append(file)
            if step==0:word_scores=score_vocab(m,v,questions)
            for cid,row in v.items():
                for arm,seq in row.items():
                    if any(not ok for ok in chk[cid].get(arm, [])):
                        step_failures.append(dict(case=cid,arm=arm,step=step,checks=chk[cid][arm]))
                    hist=histories[arm][cid]
                    if not hist or hist[-1] not in eos:hist.append(int(widen(seq).argmax()))
            save(D/'factorial-checkpoint.json',dict(step=step,files=files,failures=step_failures,
                histories={arm:{cid:histories[arm][cid] for cid in wanted} for arm in SCI}))
            if step_failures:break
            checked_dir(D,384*2**20,operation='原生生成后续分片')
        generation={cid:{arm:score_text(m,histories[arm][cid],eos) for arm in SCI} for cid in wanted}
    qout=[]
    for row,q in zip(rows,questions,strict=True):
        cid=q['case_id'];a=original[cid]
        qout.append(q|dict(output=a['output'],eos=a['eos'],first_id=a['first_id'],original_tokens=a['generated_ids'],
            original_field=states[cid][2,:4].tolist(),model_measured=True,calibration=row['checks'],passed=row['passed'],
            raw_dose=row['dose'],scores=word_scores[cid],generation=generation.get(cid) if generation is not None else None))
    write_lines(D/'case_results.jsonl',qout)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],n=len(qout),gate_pass=gate,
        calibration_pass=sum(x['passed'] for x in rows),sentinels=ss,step_failures=step_failures,files=files,
        accumulated_steps=accumulated,main_valid=gate and not step_failures,failures=Counter(f for x in rows for f in x['failed'])))
    print('Pilot diagnostics saved. Accumulated generation steps:',accumulated,flush=True)


def run():
    sentinels=freeze_check()
    tmp=checked_dir(D/'tmp',1024*2**20,operation='早期写入与晚路技术试跑缓存')
    for name in ('TEMP','TMP','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):os.environ[name]=str(tmp)
    os.environ['HF_HUB_OFFLINE']='1'
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    import torch as t
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot

    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        started=time.monotonic()
        print('Checking original inputs and 14B weights, step 0 / 40',flush=True)
        checked_model_snapshot()
        questions=lines(D/'questions.jsonl');old,original,states,baselines=load_inputs(questions)
        print('All original hashes checked, starting single CUDA engine',flush=True)
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                assert all(m.tok.encode(q['actual_input'],add_special_tokens=False)==q['input_ids'] for q in questions)
                print('Loaded engine in',round(time.monotonic()-started,1),'seconds',flush=True)
                execute(m,questions,sentinels,old,original,states,baselines)
            except Exception:
                traceback.print_exc(file=log)
                raise
            finally:
                m.close()
