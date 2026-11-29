"""Exact complete answers and same-name crop/colour crossover."""
import re
import shutil
import subprocess
import unicodedata
import numpy as np
from unaided_crop_identity import ROOT,MODEL,PARENT,SITES,LEX,read,save,lines,write_lines,file_sha


def normalize(t):
    s=unicodedata.normalize('NFKC',t).strip().casefold().removesuffix('.').strip()
    for a,b in [('**','**'),('"','"'),("'","'"),('“','”')]:
        if s.startswith(a) and s.endswith(b) and len(s)>len(a)+len(b):s=s[len(a):-len(b)].strip();break
    return ' '.join(s.removesuffix('.').split())


def classify(t,ended):
    s=normalize(t)
    if not ended:return None,'truncated'
    for k,v in LEX.items():
        if s in v:return k,'common name'
    if s=='unknown':return None,'unknown'
    if s in ('yam','yams'):return None,'yam ambiguous'
    if s in ('fruit','vegetable','root','root crop','tuber','plant'):return None,'broad'
    if s in ('solanum tuberosum','ipomoea batatas','prunus persica','persea americana','malus domestica'):return None,'scientific name only'
    if re.search(r'\bor\b|,|/',s):return None,'multiple or qualified'
    return None,'other verbatim'


def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);native=read(w/'native.json');qs=lines(w/'questions.jsonl')
    ans={a['case_id']:a for a in lines(w/'native-answers.jsonl')}
    old={a['case_id']:a for a in lines(PARENT/'case_results.jsonl')}
    prov=dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short','--untracked-files=no'],cwd=ROOT)),
        model_revision=native['weights'],model_path=str(MODEL),seed=3209)
    assert native['positions']==SITES
    ref={};seen=set();dims=0;prefix_equal={}
    for n,h in native['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            fp=lambda x:(x.astype(np.uint32)<<16).view(np.float32)
            fields={k:d[k] for k in ('embed','before20','write20','after20','after39')}
            val=(fp(fields['before20'])+fp(fields['write20'])).view(np.uint32)
            assert np.array_equal(((val+0x7fff+((val>>16)&1))>>16).astype(np.uint16),fields['after20']);dims+=val.size
            logits=fp(d['logits'])
            for j,cid in enumerate(d['ids'].tolist()):
                assert cid not in seen and logits[j].argmax()==ans[cid]['generated_ids'][0] and np.isfinite(logits[j]).all()
                seen.add(cid);prefix_equal[cid]={}
                for k,v in fields.items():
                    if k not in ref:ref[k]=v[j,0].copy()
                    prefix_equal[cid][k]=np.array_equal(ref[k],v[j,0])
    assert seen==set(ans) and dims==len(qs)*4*5120 and all(all(x.values()) for x in prefix_equal.values())
    rows=[]
    for q in qs:
        cid=q['case_id'];a=ans[cid];ids=a['generated_ids'];eos=a['eos']
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert eos==(ids[-1] in native['eos']) and tok.decode(ids[:-1] if eos else ids,skip_special_tokens=False)==a['output']
        assert tok.decode(ids[:1],skip_special_tokens=False)==a['first_text']
        crop,kind=classify(a['output'],eos);key=q['id'];target=q['target']
        if eos and q['name'] and normalize(a['output'])==normalize(q['name']):kind='repeated name'
        original=[old[k] for k in (key+'/0',key+'/1') if k in old]
        prior=[dict(case=z['case_id'],answer=z['output'],basic=z['basic'],target=z['expected'],correct=z['correct']) for z in original]
        rows.append({k:q[k] for k in ('id','case_id','noun','role','target')}|a|dict(crop=crop,answer_key=normalize(a['output']),kind=kind,
            intended=crop==target if target else None,
            attested=(crop==target or (key=='henry' and crop=='peach')) if target else None,
            punctuation_related_peach=key=='spell' and crop=='peach',parent_colours=prior,provenance=prov))
    by={z['id']:z for z in rows};primary=[z for z in rows if z['role']=='primary'];assert len(primary)==4 and all(len(r['parent_colours'])==2 for r in primary)
    gates=dict(positive_controls=all(by[k]['intended'] for k in ('hass','granny')),blank_unknown=by['blank']['kind']=='unknown',
        eos=all(r['eos'] for r in primary+[by[k] for k in ('hass','granny','blank')]),
        at_least_three=sum(r['intended'] for r in primary)>=3,
        previous_exceptions_both=all(by[k]['intended'] for k in ('molly','henry')),
        compared_decoys=all(by[k]['intended'] and by[k]['answer_key']!=by[c]['answer_key'] for k,c in [('molly','pctrl'),('henry','sctrl')]))
    joint={};collisions=[]
    for r in primary:
        oldok=all(z['correct'] for z in r['parent_colours'])
        label=f"identity_{int(r['intended'])}_colour_{int(oldok)}";joint.setdefault(label,[]).append(r['noun'])
    for k in ('ken','molly','bea','henry','code','spell'):
        if by[k]['crop'] in ('potato','sweet potato') and by[k]['crop']!=by[k]['target']:collisions.append(k)
    save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],provenance=prov,objective='无作物提示的品种识别',questions=len(rows),
       ended=sum(r['eos'] for r in rows),intended=sum(r['intended'] for r in primary),attested=sum(r['attested'] for r in primary),
       majority_baseline=2,blank_baseline=sum(r['target']==by['blank']['crop'] for r in primary),cross=joint,cross_crop_confusions=collisions,
       gates=gates,calibrated=all(gates[k] for k in ('positive_controls','blank_unknown','eos')),passed=all(gates.values()),independent_target_crops=2,interventions=0))
    write_lines(w/'case_results.jsonl',rows)
    save(w/'validation.json',dict(original_answers_decoded=len(rows),full_vocab_argmax=len(seen),prefix_bitwise=prefix_equal,
        b20_addition_coordinates=dims,fixed_start=0,blank_has_no_name=True,source_identity=read(w/'history.json')['parent']))
    roles={n:'native_field' for n in native['files']};roles.update({'native.json':'reproducibility','native-answers.jsonl':'evidence','validation.json':'evidence','sources.json':'evidence'})
    for n in ('registration.json','history.json','preflight.json'):roles[n]='reproducibility'
    for n in read(w/'protocol.json')['analysis']['selection']['dependencies']:
        src=ROOT/n;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    print('Recomputed native outputs and joined prior colours. Frozen gates:',gates,flush=True)
