"""Gather exact native word-form logits from verified full vocabularies and archived Qwen states."""
from contextlib import redirect_stdout
import hashlib
import os
import sys
import time
import numpy as np
from fine_spelling_history import D,REQUEST,FINE,ROOT,read,save,checked_dir,file_sha
from unaided_colour_memory import lines,write_lines,MODEL

def collect():
    if (D/'capture.json').exists():
        assert all(file_sha(D/n)==v for n,v in read(D/'capture.json')['artifacts'].items())
        return
    import torch
    from shared.dist_protocol.mechanism_trace import GpuLease
    from b39_color_readout import terminal
    from transformers import AutoTokenizer
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    from source_binding_resources import resources
    checked_dir(D,1024**3,operation='复用完整词表，核验其余答前状态的拼写读出')
    cache=D/'tmp';cache.mkdir(exist_ok=True)
    for name in ('TEMP','TMP','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):os.environ[name]=str(cache)
    m=read(D/'spelling.json');mapping=m['mapping'];ids=sorted({v['id'] for forms in mapping.values() for v in forms.values() if v['id'] is not None})
    hist=read(D/'history.json')['parents'];tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old=lines(FINE/'case_results.jsonl');req=lines(REQUEST/'readouts.jsonl')
    central={r['case_id']:r for r in old}
    raw={};hashes={};native_top={};source={};initial=time.monotonic()
    def record(key,bits,expected,where):
        logits=(bits.astype('uint32')<<16).view('float32')
        assert bits.shape==(151936,) and np.isfinite(logits).all()
        assert int(logits.argmax())==expected['first']
        assert float(logits.max())==expected['first_logit']
        assert np.array_equal(logits[[mapping[w]['lower']['id'] for w in m['words']]],expected['fine'])
        sha=hashlib.sha256(bits.tobytes()).hexdigest()
        if 'vocabulary_sha' in expected:assert sha==expected['vocabulary_sha']
        raw[key]=bits[ids].copy();hashes[key]=sha;source[key]=where;native_top[key]=expected['first']
    for n,sha in read(FINE/'capture.json')['files'].items():
        assert hist[FINE.name]['files'][n]==file_sha(FINE/n)==sha
        with np.load(FINE/n) as z:
            for j,k in enumerate(z['ids'].tolist()):
                r=central[k];assert (r['measured']['file'],r['measured']['row'])==(n,j)
                record(k,z['bf16'][j],r['measured'],dict(panel='3567',file=n,row=j))
    with np.load(REQUEST/'answer-states.npz') as z:
        assert file_sha(REQUEST/'answer-states.npz')==hist[REQUEST.name]['files']['answer-states.npz']
        states=dict(zip(z['ids'].tolist(),z['bf16'],strict=True))
    available={tuple(r['input_ids']):r for r in old};todo=[]
    for r in req:
        k=r['case_id'];v=r['measured']
        if not v:continue
        prev=available.get(tuple(r['input_ids']))
        if prev is None:todo.append(r);continue
        pk=prev['case_id'];assert hashes[pk]==v['vocabulary_sha'] and prev['generated_ids']==r['generated_ids']
        raw[k]=raw[pk];hashes[k]=hashes[pk];source[k]=dict(panel='3567',same_as=pk);native_top[k]=v['first']
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Full-vocabulary reuse',len(raw),'; additional terminal readouts 0 /',len(todo),flush=True)
        with GpuLease(),torch.inference_mode():
            project=terminal()
            for offset in range(0,len(todo),8):
                batch=todo[offset:offset+8];keys=[r['case_id'] for r in batch]
                mat=np.stack([states[k] for k in keys+[keys[-1]]*(8-len(keys))])
                values=project(torch.from_numpy(mat).view(torch.bfloat16).cuda())[:len(keys)]
                bits=torch.from_numpy(values).to(torch.bfloat16).view(torch.uint16).numpy()
                for j,r in enumerate(batch):record(r['case_id'],bits[j],r['measured'],dict(panel='3568',field=r['field']))
                done=offset+len(keys);elapsed=time.monotonic()-initial
                print('Terminal projection',done,'/',len(todo),'elapsed',round(elapsed,2),'ETA',round(elapsed*(len(todo)-done)/done,1),resources(),flush=True)
    catalog=[]
    for r in old:
        catalog.append(dict(case_id=r['case_id'],panel='survey',noun=r['noun'],id=r['noun'],frame=r['frame'],attribute='color',expected=r['R'],stage=r['split'],family_id=r['family_id'],
              prompt=r['prompt'],actual_input=r['actual_input'],input_ids=r['input_ids'],generated_ids=r['generated_ids'],output=r['free'],eos=r['eos'],first=r['measured']['first'],basic_groups=r['measured']['group'],missing=None))
    for r in req:
        catalog.append(dict(case_id=r['case_id'],panel=r.get('panel','reference'),noun=r['noun'],id=r['id'],frame=r['frame'],attribute=r.get('attribute','color'),expected=r['expected'],stage=r.get('old_split',r['stage']),family_id=r['family_id'],
               prompt=r['prompt'],actual_input=r['actual_input'],input_ids=r['input_ids'],generated_ids=r['generated_ids'],output=r['output'],eos=r['eos'],first=r['first'],basic_groups=r['basic_groups'],missing=r['missing']))
    unique={}
    for r in catalog:
        k=r['case_id'];g=r['generated_ids'];assert r['first']==g[0] and r['output']==tok.decode(g[:-1] if r['eos'] else g,skip_special_tokens=False)
        r['first_text']=tok.decode(g[:1]);r['field']=source.get(k)
        if k in raw:
            assert r['first']==native_top[k]
            logits=(raw[k].astype('uint32')<<16).view('float32')
            r['values']={f:[float(logits[ids.index(mapping[w][f]['id'])]) if mapping[w][f]['id'] is not None else None for w in m['words']] for f in m['forms']}
            r['vocab_sha']=hashes[k]
        else:r['values']=None;r['vocab_sha']=None
        key=tuple(r['input_ids'])
        if key in unique:
            assert unique[key]['generated_ids']==g and unique[key]['vocab_sha']==r['vocab_sha']
        r['unique_id']=unique.setdefault(key,r)['case_id']
        r['outcomes']={}
        for f in m['forms']:
            first=[];starts=[];exact=[]
            for w in m['words']:
                v=mapping[w][f]
                if v['id']==g[0]:first.append(w)
                if len(v['sequences'])==1 and v['sequences'][0]['prefix_preserved']:tail=v['sequences'][0]['ids']
                else:
                    enc=tok.encode(r['actual_input']+v['text'],add_special_tokens=False)
                    tail=enc[len(key):] if tuple(enc[:len(key)])==key else []
                if tail and g[:len(tail)]==tail:starts.append(w)
                if r['eos'] and r['output']==v['text']:exact.append(w)
            r['outcomes'][f]=dict(first=first,starts=starts,exact=exact)
    assert len({r['case_id'] for r in catalog})==len(catalog)
    write_lines(D/'case_results.jsonl',catalog)
    keys=sorted(raw);np.savez_compressed(D/'word-field.npz',ids=keys,token_ids=ids,bf16=np.stack([raw[k] for k in keys]))
    save(D/'capture.json',dict(all_rows=len(catalog),unique=len(unique),measured_rows=len(raw),unique_measured=len({r['unique_id'] for r in catalog if r['values']}),vocabulary_rows_reused=len(raw)-len(todo),reprojected=len(todo),all_hashes_matched=True,seconds=time.monotonic()-initial,
         artifacts={n:file_sha(D/n) for n in ('word-field.npz','case_results.jsonl')}))
    print('Calibrated',len(keys),'rows,',len(todo),'projections',flush=True)
