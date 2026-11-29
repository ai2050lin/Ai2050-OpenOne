"""Validate actual free answers, native coordinates and the frozen grape-specific gate."""
from pathlib import Path
import shutil
import numpy as np
from unaided_grape_names import ROOT,MODEL,COLORS,NAMES,SITES,read,save,lines,write_lines,file_sha

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    native=read(w/'native.json');qs=lines(w/'questions.jsonl');ans={r['case_id']:r for r in lines(w/'native-answers.jsonl')}
    assert native['positions']==SITES
    seen=set();size=0
    fp=lambda bits:(bits.astype(np.uint32)<<16).view(np.float32)
    for n,h in native['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            s=(fp(d['before20'])+fp(d['write20'])).view(np.uint32)
            assert np.array_equal(((s+0x7fff+((s>>16)&1))>>16).astype(np.uint16),d['after20']);size+=s.size
            for j,cid in enumerate(d['ids'].tolist()):
                assert cid not in seen;seen.add(cid);x=fp(d['logits'][j])
                assert np.isfinite(x).all() and x.argmax()==ans[cid]['generated_ids'][0]
    assert seen==set(ans) and size==len(qs)*4*5120
    rows=[]
    for q in qs:
        a=ans[q['case_id']];ids=a['generated_ids'];e=a['eos'];raw=a['output'];task=q['task'];target=q['target']
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'] and e==(ids[-1] in native['eos'])
        assert tok.decode(ids[:-1] if e else ids,skip_special_tokens=False)==raw
        key=raw.strip().lower().removesuffix('.')
        if task=='alias' and target!='unknown':
            for suffix in (' grapes',' grape'):
                if key.endswith(suffix):key=key[:-len(suffix)];break
        ok=e and (raw==target if task=='skin' else key in q['accepted'])
        near=e and task=='skin' and ((target=='green' and key in ('yellow','amber','yellow-green')) or (target=='black' and key in ('blue','purple','blue-black','dark purple','dark blue')))
        rows.append({k:q[k] for k in ('case_id','name','family_id','task','target','frame')}|a|dict(correct=bool(ok) if target else None,exact_counterpart=(e and key==target) if task=='alias' else None,
            shade=bool(near),counterexample='与冻结答案或格式不同' if target and not ok else None))
    by={r['case_id']:r for r in rows};g={}
    for cv in ('sultanina','syrah'):
        pair=[n for n in NAMES if n[2]==cv];target=pair[0][3];named=[by[f'{n[0]}/skin/{f}'] for n in pair for f in (0,1)]
        baselines=[by['generic/skin/'+str(f)] for f in (0,1)]
        cond=dict(crop=all(by[n[0]+'/crop']['correct'] for n in pair),aliases=all(by[n[0]+'/alias']['correct'] for n in pair),
             named_both_frames=all(r['correct'] for r in named),exceeds_default_both=all(r['eos'] and r['output'] in COLORS and r['output']!=target for r in baselines),
             blank=by['blank/alias']['correct'])
        g[cv]=dict(conditions=cond,passed=all(cond.values()),hits=sum(r['correct'] for r in named),default_hits=sum(int(r['eos'] and r['output']==target)*2 for r in baselines))
    write_lines(w/'case_results.jsonl',rows)
    save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],questions=len(rows),ended=sum(r['eos'] for r in rows),cultivars=g,passed=[k for k,v in g.items() if v['passed']],crops=1,interventions=0))
    save(w/'validation.json',dict(inputs=len(qs),full_vocabulary_argmax=len(seen),B20_coordinates=size,native_precision='BF16',prompt_positions=SITES))
    roles={n:'native_field' for n in native['files']}
    roles.update({'native.json':'reproducibility','native-answers.jsonl':'evidence','sources.json':'evidence','validation.json':'evidence',
                  'history.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility'})
    for name in read(w/'protocol.json')['analysis']['selection']['deps']:
        path=ROOT/name;shutil.copyfile(path,w/path.name);roles[path.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    print('Frozen grape gates',g,flush=True)
