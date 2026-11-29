"""Frozen literal and bounded-phrase scoring, including EOS and same-prefix controls."""
import os
import re
from collections import Counter
import numpy as np

from unaided_request_pilot import COLORS, MODEL, POSITIONS, ROOT, SOURCE, file_sha, lines, read, save, write_lines

def classify(text,noun,target,ended,attribute):
    if not ended:
        return '截断'
    words=re.findall(r"[a-z]+",text.strip().lower())
    basic=['gray' if word=='grey' else word for word in words]
    colors={w for w in basic if w in COLORS}
    if attribute=='shape':
        return '非色回答' if words and not colors else '空或含色词'
    clean=text.strip().lower()
    if clean==target:
        return '原词命中'
    if clean=='grey' and target=='gray':
        return '等义拼写'
    if len(colors)>1:
        return '多个色词'
    if not colors:
        return '未识别基本色'
    color,=colors
    spelling='gr[ae]y' if color=='gray' else re.escape(color)
    name=re.escape(noun.lower())
    subject=rf"(?:it|(?:a |an |the )?{name})"
    grammar=rf"(?:(?:{subject} (?:is|looks)|it['’]s) (?:(?:usually|generally|typically|mostly|commonly) )?)?{spelling}[.!]?"
    if re.fullmatch(grammar,clean):
        return '短语命中' if color==target else '其他基本色'
    return '未判定表述'


def score(work):
    from transformers import AutoTokenizer
    from tools.provenance import check_provenance
    from tests.glm5.run_routine_test import checkout_revision
    from subprocess import run
    questions=lines(work/'questions.jsonl')
    answers=lines(work/'native-answers.jsonl')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    native=read(work/'native.json')
    assert native['exact'] and native['positions']==POSITIONS
    state = run(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short','--untracked-files=normal'],cwd=ROOT,capture_output=True,check=True)
    prov=dict(git_sha=checkout_revision(),git_dirty=bool(state.stdout),model_path=str(MODEL),model_revision=native['weights'],seed=3195)
    assert not check_provenance(dict(provenance=prov))
    qout=[];before={};same=[]
    for name,sha in native['files'].items():
        assert file_sha(work/name)==sha
        with np.load(work/name,allow_pickle=False) as z:
            for j,cid in enumerate(z['ids'].tolist()):
                pre=tuple(z[k][j,0].tobytes() for k in ('before20','write20','after20','after39'))
                pair=cid.rsplit('/',1)[0]
                if pair in before:
                    same.append(pre==before.pop(pair))
                else:
                    before[pair]=pre
    for q,a in zip(questions,answers,strict=True):
        assert q['case_id']==a['case_id']
        row=dict(case_id=q['case_id'],name=q['noun'],attribute=q['attribute'],frame=q['frame'],expected=q['expected'],
                 family=q['family_id'],generated_ids=a['generated_ids'],first_id=a['first_id'],scores=a['scores'],provenance=prov,readouts=q['sites'],budget={})
        for cap in (8,32):
            ids=a['generated_ids'][:cap]
            eos=ids[-1] in native['eos']
            text=tok.decode(ids[:-1] if eos else ids,skip_special_tokens=False)
            observed=classify(text,q['noun'],q['expected'],eos,q['attribute'])
            row['budget'][str(cap)]=dict(output=text,eos=eos,label=observed)
            if cap==32:
                assert eos==a['eos'] and text==a['output']
        qout.append(row)
    assert not before and len(same)*2==len(questions) and all(same)
    totals=[]
    for cap in (8,32):
        for f in (0,1):
            for attr in ('color','shape'):
                rows=[r['budget'][str(cap)] for r in qout if r['frame']==f and r['attribute']==attr]
                n=len(rows);eos=sum(v['eos'] for v in rows)
                counted=Counter(v['label'] for v in rows)
                hits=sum(counted[k] for k in ['原词命中','等义拼写','短语命中'])
                single=sum(v['eos'] and v['output'].strip().lower() in [*COLORS,'grey'] for v in rows)
                gate=eos/n>=.90 and (hits/n>=.65 and single/n>=.85 if attr=='color' else counted['非色回答']/n>=.75)
                totals.append(dict(cap=cap,frame=f,attribute=attr,n=n,eos=eos,hits=hits if attr=='color' else None,
                    single=single if attr=='color' else None,counts=dict(counted),passed=gate))
    budget=next((c for c in (8,32) if all(r['passed'] for r in totals if r['cap']==c)),None)
    s=dict(run=read(work/'registration.json')['id'],provenance=prov,conditions=totals,minimum_budget=budget,questions=len(questions),
           families=len({r['family'] for r in qout}),identical_prefix=len(same),interventions=0)
    write_lines(work/'case_results.jsonl',qout);save(work/'conclusion.json',s)
    names={'native-answers.jsonl':'evidence','native.json':'reproducibility','preflight.json':'reproducibility',
        'history.json':'reproducibility','registration.json':'reproducibility',**dict.fromkeys(native['files'],'native_field')}
    import shutil
    for n in ['unaided_request_pilot_score.py','unaided_colour_run.py','unaided_colour_memory.py','real_object_color_atlas.py']:
        shutil.copyfile(SOURCE.with_name(n),work/n)
        names[n]='reproducibility'
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important') for k,v in names.items()]))
    print('Calibrated',len(qout),'prompts;',len(same),'prefix checks. Common budget:',budget,flush=True)
