"""Recompute only the original Qwen normalization and vocabulary projection."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
import os
import sys
import time
import numpy as np
from fine_colour_history import D,PARENT,ROOT,read,save,file_sha,checked_dir
from unaided_colour_memory import MODEL,COLORS,lines,write_lines

def collect():
    import torch
    from transformers import AutoTokenizer
    from shared.dist_protocol.mechanism_trace import GpuLease
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    from b39_color_readout import terminal
    from source_binding_resources import resources
    if (D/'capture.json').exists():
        cap=read(D/'capture.json')
        assert all(file_sha(D/n)==h for n,h in cap['files'].items())
        return
    checked_dir(D,1024**3,operation='复算答前状态的细色词读出')
    for k,n in [('TMP','tmp'),('TEMP','tmp'),('TORCHINDUCTOR_CACHE_DIR','tmp/inductor'),('TRITON_CACHE_DIR','tmp/triton')]:
        p=D/n;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
    meta=read(D/'history.json')['parents'][PARENT.name]['hashes']
    assert all(file_sha(PARENT/n)==meta[n] for n in ('case_results.jsonl','position-fields.npz','protocol.json','items.jsonl'))
    parent=lines(PARENT/'case_results.jsonl');qids=[q['case_id'] for q in lines(D/'panel.jsonl')]
    with np.load(PARENT/'position-fields.npz') as src:
        assert src['ids'].tolist()==qids==[r['case_id'] for r in parent]
        states=src['bf16'][:,1].copy()
    assert states.shape==(len(qids),5120) and states.dtype==np.uint16
    lex=read(D/'lexicon.json');ids=[v['id'] for v in lex['words']];basic=[lex['basic'][c] for c in COLORS]
    choice=read(PARENT/'protocol.json')['analysis']['selection']['choices']
    cfg=read(MODEL/'config.json');tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    eos=read(MODEL/'generation_config.json')['eos_token_id'];eos=[eos] if isinstance(eos,int) else eos
    checks=[];files={};rows=[];start=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Checking original Qwen3-14B snapshot; 0 /',len(qids),flush=True)
        with GpuLease(),torch.inference_mode():
            project=terminal()
            for i in range(0,len(qids),8):
                block=states[i:i+8];n=len(block)
                if n<8:block=np.concatenate([block,np.repeat(block[-1:],8-n,axis=0)])
                z=project(torch.from_numpy(block).view(torch.bfloat16).cuda())[:n]
                assert z.shape==(n,cfg['vocab_size']) and np.isfinite(z).all()
                gpu=torch.from_numpy(z).cuda();group=torch.stack([gpu[:,ix].logsumexp(-1) for ix in choice],dim=1).cpu().numpy()
                bi=torch.from_numpy(z).to(torch.bfloat16).view(torch.uint16).numpy()
                assert np.array_equal((bi.astype('uint32')<<16).view('float32'),z)
                name=f'vocabulary-{i//8:03}.npz'
                np.savez_compressed(D/name,ids=qids[i:i+n],bf16=bi);files[name]=file_sha(D/name)
                for j,id in enumerate(qids[i:i+n]):
                    r=parent[i+j];at=int(z[j].argmax());end=r['ids'][-1] in eos
                    group_error=float(np.max(np.abs(group[j]-np.array(r['scores']))))
                    checks.append(dict(id=id,winner=at==r['first_id'],group_error=group_error,
                        decode=end==r['eos'] and end and tok.decode(r['ids'][:-1])==r['text'] and tok.encode(r['actual_input'],add_special_tokens=False)==r['input_ids']))
                    raw=z[j,ids];br=z[j,basic];rows.append(dict(case_id=id,first=at,first_logit=float(z[j,at]),fine=raw.tolist(),basic=br.tolist(),
                       group=group[j].tolist(),file=name,row=j,ties=int((z[j]==z[j,at]).sum())))
                elapsed=time.monotonic()-start
                print('Projection',i+n,'/',len(qids),'elapsed',round(elapsed,1),'ETA',round(elapsed*(len(qids)-i-n)/(i+n),1),resources(),flush=True)
        write_lines(D/'token-values.jsonl',rows)
        ok=all(v['winner'] and v['decode'] and v['group_error']<=1e-5 for v in checks)
        save(D/'capture.json',dict(passed=ok,checks=checks,count=len(rows),files=files,vocab=cfg['vocab_size'],seconds=time.monotonic()-start,
             source=meta['position-fields.npz'],version=file_sha(__file__),stamp=datetime.now(timezone.utc).isoformat(),max_group_error=max(v['group_error'] for v in checks)))
        print('Calibrated',ok,'rows',len(rows),flush=True)
