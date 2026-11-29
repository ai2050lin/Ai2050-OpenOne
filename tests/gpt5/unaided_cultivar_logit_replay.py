"""Recover the frozen max-over-spellings metric from original answer-position BF16 vectors."""
from datetime import datetime
from functools import partial
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np

from unaided_cultivar_parts import OUT,ROOT,COLORS,read,save,lines,write_lines,file_sha
from real_object_color_atlas import logits_info

ENTRY=Path(__file__).resolve()


def register(w):
    assert not (w/'native-answers.jsonl').exists()
    save(OUT/'readout-correction-plan.json',dict(time=datetime.now(ZoneInfo('America/Chicago')).isoformat(),
        run=read(OUT/'registration.json')['id'],script_sha256=file_sha(ENTRY),before_opening_outputs=True,
        issue='Frozen text requested per-hue maximum of spelling logits. Shared collector produces logsumexp.',
        fix='After first upload and GPU lease release replay only native final normalization and output projection with unchanged weight snapshot, batch shape and stored B39 final BF16. First full-vocabulary argmax and all 396 logged spelling sums must match exactly; else report technical readout failure. Preserve both first-stage files and both sets of margins. Only maxima used in primary D gate. Never change behavioral labels, threshold, observed outputs or materials. No prompt re-generation and no activation intervention.'))


def replay(w):
    import torch
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    seal=read(OUT/'readout-correction-plan.json')
    assert seal['script_sha256']==file_sha(ENTRY) and seal['run']==read(w/'registration.json')['id']
    shutil.copyfile(OUT/'readout-correction-plan.json',w/'readout-correction-plan.json')
    initial=read(w/'server-receipt.json')
    for src,backup in [('case_results.jsonl','acquired-logsumexp-cases.jsonl'),('conclusion.json','acquired-logsumexp-summary.json')]:
        if not (w/backup).exists():
            server=next(x for x in initial['artifacts'] if x['name']==src)
            assert server['sha256']==file_sha(w/src)
            shutil.copyfile(w/src,w/backup)
    plan=read(w/'protocol.json');choice=plan['analysis']['selection']['choices'];batch=plan['acquisition']['generation']['batch']
    native=read(w/'native.json');raw={r['case_id']:r for r in lines(w/'native-answers.jsonl')}
    checked_model_snapshot()
    decisions={};maximum_error=0.
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            for name,sha in native['files'].items():
                assert file_sha(w/name)==sha
                with np.load(w/name,allow_pickle=False) as z:
                    ids=z['ids'].tolist();x=z['after39'][:,-1].copy()
                n=len(x)
                if n<batch:x=np.concatenate([x,np.repeat(x[-1:],batch-n,axis=0)])
                hs=torch.from_numpy(x).view(torch.bfloat16).cuda()
                logits=m.logits(hs)
                combined=logits_info(logits,choice).cpu().tolist()
                first=logits.argmax(-1).tolist()
                variants=[logits[:n,index].float().cpu().tolist() for index in choice]
                for i,cid in enumerate(ids):
                    prior=raw[cid]
                    err=max(abs(a-b) for a,b in zip(combined[i],prior['scores'],strict=True))
                    maximum_error=max(err,maximum_error)
                    assert err==0 and first[i]==prior['first_id']
                    decisions[cid]=dict(maxima={colour:max(v[i]) for colour,v in zip(COLORS,variants,strict=True)},
                        variants={colour:v[i] for colour,v in zip(COLORS,variants,strict=True)})
        finally:m.close()
    assert set(decisions)==set(raw)
    save(w/'variant-readout.json',dict(results=decisions,variant_token_ids=dict(zip(COLORS,choice)),max_logsumexp_error=maximum_error,
        first_argmax_matching=len(raw),old_summary_sha256=file_sha(w/'acquired-logsumexp-summary.json')))
    rows=lines(w/'acquired-logsumexp-cases.jsonl');s=read(w/'acquired-logsumexp-summary.json')
    for r in rows:
        r['spelling_logsumexp']=r['scores'];r['scores']=decisions[r['case_id']]['maxima']
        r['logsumexp_margin']=r['margin'];target=r['expected']
        r['margin']=r['scores'][target]-max(v for k,v in r['scores'].items() if k!=target) if target else None
        r['score_aggregation']='maximum of predeclared spellings'
    for f in s['frames']:
        targets={r['subject']:r['scores'] for r in rows if r['frame']==f['frame'] and r['part']=='outer flesh'}
        h,t=targets['hayward'],targets['hort'];f['logsumexp_D']=f['D']
        f['D']=(h['green']-h['yellow'])-(t['green']-t['yellow'])
        f['gates']['colour_margin']=f['D']>=1
    s['passed']=all(all(f['gates'].values()) for f in s['frames'])
    s['score_recovery']='Matched all full-vocabulary first choices and variant logsumexp from native B39 readback; applied frozen maximum.'
    write_lines(w/'case_results.jsonl',rows);save(w/'conclusion.json',s)
    print(f'{len(raw)} full-vocabulary argmax and {len(raw)*len(choice)} logsumexp scores matched exactly. Frozen maximum restored.',flush=True)


if __name__=='__main__':
    work=Path(read(OUT/'work.json')['work'])
    if sys.argv[1]=='register':register(work)
    elif sys.argv[1]=='verify':replay(work)
