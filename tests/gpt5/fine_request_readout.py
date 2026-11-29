"""Recover requested single-token logits from archived final states without generating text."""
from contextlib import redirect_stdout
import hashlib
import os
import sys
import time
import numpy as np
from fine_request_history import BASE,D,FINE,PILOT,REQUEST,ROOT,file_sha,read,save,checked_dir
from unaided_colour_memory import COLORS,MODEL,lines,write_lines

def collect():
    if (D/'capture.json').exists():
        assert all(file_sha(D/n)==v for n,v in read(D/'capture.json')['artifacts'].items())
        return
    import torch
    from shared.dist_protocol.mechanism_trace import GpuLease
    from transformers import AutoTokenizer
    from b39_color_readout import terminal
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    from source_binding_resources import resources
    checked_dir(D,1024**3,operation='复算已过行为门的属性请求与中性参照')
    cache=D/'tmp';cache.mkdir(exist_ok=True)
    for key in ('TEMP','TMP','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):os.environ[key]=str(cache)
    lex=read(D/'lexicon.json');word_ids=[w['id'] for w in lex['words']]
    basic=[lex['basic'][h] for h in COLORS]
    hist=read(D/'history.json')['parents']
    ref=lines(D/'reference.jsonl');panel=lines(D/'panel.jsonl')
    audit=read(D/'material.json');state={};where={};native={};original={}
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    eos=read(MODEL/'generation_config.json')['eos_token_id'];eos=set(eos if isinstance(eos,list) else [eos])
    measured_ids={q['case_id'] for q in ref}|{q['case_id'] for q in panel if q['panel']=='request' and audit['request']['frames'][str(q['frame'])]['individually_passed']}
    choices=read(REQUEST/'protocol.json')['analysis']['selection']['choices']
    for tag,base,questions in [('reference',BASE,ref),('request',REQUEST,[q for q in panel if q['panel']=='request']),('pilot',PILOT,[q for q in panel if q['panel']=='pilot'])]:
        meta=hist[base.name];work=ROOT/meta['work'];n=read(work/'native.json')
        assert n['exact'] and read(work/'protocol.json')['analysis']['selection']['choices']==choices
        qs={q['case_id']:q for q in questions}
        for v in lines(work/'native-answers.jsonl'):
            k=v['case_id']
            if k not in qs:continue
            ids=v['generated_ids'];q=qs[k]
            assert ids and ids[0]==v['first_id'] and (ids[-1] in eos)==v['eos']
            assert tok.decode(ids[:-1] if v['eos'] else ids,skip_special_tokens=False)==v['output']
            native[k]=v;original[k]=q
        for name,sha in n['files'].items():
            assert meta['files'][name]==file_sha(work/name)==sha
            with np.load(work/name,allow_pickle=False) as z:
                for row,k in enumerate(z['ids'].tolist()):
                    if k not in qs:continue
                    where[k]=dict(run=meta['run'],file=name,sha=sha,row=row,site=3,prompt_index=qs[k]['sites'][-1])
                    if k in measured_ids:state[k]=z['after39'][row,3].copy()
    assert set(state)==measured_ids and set(native)==set(where)==set(original)
    stored={r['actual_input']:r for r in lines(FINE/'case_results.jsonl')}
    statefile=FINE.parent/'two_frame_typical_v1/position-fields.npz'
    assert file_sha(statefile)==hist[statefile.parent.name]['files'][statefile.name]
    with np.load(statefile) as z:verified_ref=dict(zip(z['ids'].tolist(),z['bf16'][:,1],strict=True))
    reusable={}
    for q in ref:
        k=q['case_id'];r=stored.get(q['actual_input'])
        if r:
            assert r['input_ids']==q['input_ids'] and np.array_equal(state[k],verified_ref[r['case_id']])
            assert native[k]['generated_ids']==r['generated_ids']
            wh=r['measured']
            assert file_sha(FINE/wh['file'])==hist[FINE.name]['files'][wh['file']]
            with np.load(FINE/wh['file']) as z:
                assert z['ids'][wh['row']]==r['case_id']
                reusable[k]=(z['bf16'][wh['row']].copy(),r['case_id'])
    results={};checks=[];start=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('First-step readout 0 /',len(measured_ids),'exact reusable vocabulary rows',len(reusable),flush=True)
        with GpuLease(),torch.inference_mode():
            project=terminal()
            def record(k,bits,why):
                z=(bits.astype('uint32')<<16).view('float32')
                assert np.isfinite(z).all()
                gpu=torch.from_numpy(z).cuda()
                g=[float(gpu[ix].logsumexp(0).item()) for ix in choices]
                v=native[k];top=int(np.argmax(z));err=float(np.max(np.abs(np.array(g)-v['scores'])))
                checks.append(dict(id=k,first=top==v['first_id'],group_error=err))
                results[k]=dict(fine=z[word_ids].tolist(),basic=z[basic].tolist(),group=g,first=top,first_logit=float(z[top]),ties=int(np.sum(z==z[top])),vocab=len(z),
                    vocabulary_sha=hashlib.sha256(bits.tobytes()).hexdigest(),origin=why)
            for k,(bits,key) in reusable.items():record(k,bits,'3567/'+key)
            todo=sorted(set(state)-set(reusable))
            for offset in range(0,len(todo),8):
                keys=todo[offset:offset+8]
                states=np.stack([state[k] for k in keys+[keys[-1]]*(8-len(keys))])
                z=project(torch.from_numpy(states).view(torch.bfloat16).cuda())[:len(keys)]
                bf=torch.from_numpy(z).to(torch.bfloat16).view(torch.uint16).numpy()
                assert np.array_equal((bf.astype('uint32')<<16).view('float32'),z)
                for k,values in zip(keys,bf,strict=True):record(k,values,'本次原模型末端投影')
                done=len(results);dt=time.monotonic()-start
                print('Projection',done,'/',len(state),'elapsed',round(dt,1),'ETA',round(dt*(len(state)-done)/done,1),resources(),flush=True)
    assert set(results)==measured_ids
    data=[]
    for k,q in original.items():
        v=native[k];cur=results.get(k)
        data.append(dict(q,field=where[k],output=v['output'],eos=v['eos'],generated_ids=v['generated_ids'],first=v['first_id'],first_text=v['first_text'],
             basic_groups=v['scores'],measured=cur,missing=None if cur else ('原发现试跑，原双问法行为门未过' if q['panel']=='pilot' else '此问法原颜色和形状行为门未过')))
    write_lines(D/'readouts.jsonl',data)
    keys=sorted(state);np.savez_compressed(D/'answer-states.npz',ids=keys,bf16=np.stack([state[k] for k in keys]))
    passed=all(v['first'] and v['group_error']<=1e-5 for v in checks)
    save(D/'capture.json',dict(passed=passed,checks=checks,count=len(state),reused=len(reusable),projected=len(todo),seconds=time.monotonic()-start,max_error=max(v['group_error'] for v in checks),
        artifacts={n:file_sha(D/n) for n in ('answer-states.npz','readouts.jsonl')}))
    print('Calibration',passed,len(state),'reused',len(reusable),flush=True)
